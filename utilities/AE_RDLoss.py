# Baseline AE codec (architecture, quantizer and arithmetic coder of CNNImageCodec.py unchanged)
# trained with a new rate-distortion loss instead of MSE:
#
#   loss = 0.9*(1 - SSIM) + 0.1*L1  +  lambda * bpp
#
#   SSIM - identical to skimage.structural_similarity used for evaluation;
#   bpp  - differentiable estimate of the bits of the quantized latent, from a small learned per-channel
#          probability model (Ballé et al. 2018). The model is used ONLY inside the loss during training;
#          the codec itself still uses the baseline quantizer (per-image max, b bits) and the baseline
#          adaptive context arithmetic coder, so the reported bpp is the real file size of the baseline coder.
#
# What is identical to the baseline: encoder/decoder layers, latent 16x16x16, ReLU latent with per-image max
# normalization, b-bit uniform quantization, training noise (uniform, scaled by batch max), optimizer (Adam 1e-3),
# batch 24, 2000 epochs, no augmentation, the context-adaptive arithmetic coder, evaluation.
#
# Usage (paths default to the repository layout, the script can be started from any directory):
#   python utilities/AE_RDLoss.py all                       # train b=1..4 on all GPUs, then evaluate
#   python utilities/AE_RDLoss.py train --bits 1 3 --gpu 0
#   python utilities/AE_RDLoss.py eval
#   python utilities/AE_RDLoss.py train --loss mse --lmbda 0  # control: retrain the baseline recipe
# Default paths: data cnn-dataset/{train,test}, baseline weights models/, results output/, figures doc/.
#
# Fine-tuning mode (recommended): start from the baseline weights ./models/*_1_b.h5 and fine-tune with
#   --init baseline --epochs 300 --lr 1e-4 --lr-decay cosine
# and run the same with --loss mse --lmbda 0 as a control: the only difference between the two is the loss.

import os
import sys
import json
import glob
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)                 # RangeCoder.py and bj_delta.py live next to this script
w = h = 128
n1M1, n2M1, n3M1 = 128, 32, 16       # as in CNNImageCodec.py


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['all', 'train', 'eval'])
    ap.add_argument('--bits', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--lmbda', type=float, default=0.1, help='weight of the rate term (0 = SSIM loss only)')
    ap.add_argument('--loss', choices=['ssim', 'mse'], default='ssim', help='distortion term')
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--init', choices=['scratch', 'baseline'], default='scratch',
                    help='baseline = start from ./models/encoder_1_b.h5 / decoder_1_b.h5')
    ap.add_argument('--lr-decay', choices=['none', 'cosine'], default='none')
    ap.add_argument('--eb-warmup', type=int, default=0,
                    help='epochs at the start during which the rate term does not act on the encoder')
    ap.add_argument('--eb-prefit', type=int, default=1500,
                    help='steps to fit the probability model to the initial latents before training')
    ap.add_argument('--gpu', type=str, default=None)
    ap.add_argument('--n-test', type=int, default=20)
    ap.add_argument('--train-dir', default=os.path.join(ROOT, 'cnn-dataset', 'train'))
    ap.add_argument('--test-dir', default=os.path.join(ROOT, 'cnn-dataset', 'test'))
    ap.add_argument('--models-dir', default=os.path.join(ROOT, 'models'), help='baseline AE weights')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'output'), help='trained models, bitstreams, tables, logs')
    ap.add_argument('--fig-dir', default=os.path.join(ROOT, 'doc'), help='figures shown in README.md')
    return ap.parse_args()


ARGS = parse_args()
OUTDIR = os.path.join(ARGS.out_dir, 'models_rdloss')
if ARGS.gpu is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = ARGS.gpu
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image

for _gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass


# ============================================================ data and metrics
def load_images(folder, n=None):
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
             if f.lower().endswith(('.png', '.bmp', '.jpg', '.jpeg'))][:n]
    return np.stack([np.asarray(Image.open(f).convert('RGB'), np.float32) / 255.0 for f in files])


def ssim_tf(x, y, win=7):
    """Per-image SSIM identical to skimage.structural_similarity(data_range=1) averaged over RGB."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    cov = win * win / (win * win - 1.0)
    f = lambda t: tf.nn.avg_pool2d(t, win, 1, 'VALID')
    ux, uy = f(x), f(y)
    vx = cov * (f(x * x) - ux * ux)
    vy = cov * (f(y * y) - uy * uy)
    vxy = cov * (f(x * y) - ux * uy)
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return tf.reduce_mean(s, axis=[1, 2, 3])


def ssim_rgb(a, b):
    from skimage.metrics import structural_similarity as ssim
    return float(np.mean([ssim(a[:, :, c], b[:, :, c], data_range=1.0) for c in range(3)]))


# ============================================================ baseline architecture (copied from CNNImageCodec.py)
def residual_block(input_tensor, filters, kernel_size=(3, 3), strides=1, downsample=False):
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding='same')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)
    if downsample or input_tensor.shape[-1] != filters:
        skip = layers.Conv2D(filters, (1, 1), strides=strides, padding='same')(input_tensor)
        skip = layers.BatchNormalization()(skip)
    else:
        skip = input_tensor
    x = layers.Add()([x, skip])
    return layers.Activation('relu')(x)


def build_encoder():
    inp = layers.Input(shape=(w, h, 3))
    x = layers.Conv2D(n1M1, (7, 7), padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = residual_block(x, n1M1, kernel_size=(5, 5))
    x = layers.AveragePooling2D((2, 2), padding='same')(x)
    x = residual_block(x, n2M1, kernel_size=(5, 5))
    x = layers.AveragePooling2D((2, 2), padding='same')(x)
    x = residual_block(x, n3M1, kernel_size=(3, 3))
    out = layers.AveragePooling2D((2, 2), padding='same')(x)
    return keras.Model(inp, out, name='encoder')


def build_decoder():
    inp = layers.Input(shape=(w // 8, h // 8, n3M1))
    x = layers.UpSampling2D(size=(2, 2))(inp)
    x = layers.Conv2D(n3M1, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(n2M1, (5, 5), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.UpSampling2D(size=(2, 2))(x)
    x = layers.Conv2D(n1M1, (7, 7), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    out = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)
    return keras.Model(inp, out, name='decoder')


# ============================================================ learned probability model for the rate term
class EntropyBottleneck(layers.Layer):
    """Non-parametric factorized density per channel (Ballé et al. 2018, appendix 6.1).
    Gives P(symbol) for the quantized latent; used only to compute the rate term of the loss."""

    def __init__(self, channels, filters=(3, 3, 3), init_scale=10.0, **kwargs):
        super().__init__(**kwargs)
        self.channels, self.filters, self.init_scale = channels, tuple(filters), init_scale

    def build(self, input_shape=None):
        f = (1,) + self.filters + (1,)
        scale = self.init_scale ** (1.0 / (len(self.filters) + 1))
        self.mats, self.biases, self.factors = [], [], []
        for i in range(len(self.filters) + 1):
            init = float(np.log(np.expm1(1.0 / scale / f[i + 1])))
            self.mats.append(self.add_weight(name='matrix%i' % i, shape=(self.channels, f[i + 1], f[i]),
                                             initializer=keras.initializers.Constant(init)))
            self.biases.append(self.add_weight(name='bias%i' % i, shape=(self.channels, f[i + 1], 1),
                                               initializer=keras.initializers.RandomUniform(-0.5, 0.5)))
            if i < len(self.filters):
                self.factors.append(self.add_weight(name='factor%i' % i, shape=(self.channels, f[i + 1], 1),
                                                    initializer='zeros'))
        super().build(input_shape)

    def _logits_cumulative(self, x):
        logits = x
        for i in range(len(self.mats)):
            logits = tf.linalg.matmul(tf.nn.softplus(self.mats[i]), logits) + self.biases[i]
            if i < len(self.factors):
                logits += tf.tanh(self.factors[i]) * tf.tanh(logits)
        return logits

    def call(self, v):                          # v: (B, H, W, C) -> likelihood of the unit-width bin around v
        shape = tf.shape(v)
        t = tf.reshape(tf.transpose(v, [3, 0, 1, 2]), [self.channels, 1, -1])
        lower = self._logits_cumulative(t - 0.5)
        upper = self._logits_cumulative(t + 0.5)
        sign = tf.stop_gradient(-tf.sign(lower + upper))
        lik = tf.abs(tf.sigmoid(sign * upper) - tf.sigmoid(sign * lower))
        lik = tf.reshape(lik, [self.channels, shape[0], shape[1], shape[2]])
        return tf.maximum(tf.transpose(lik, [1, 2, 3, 0]), 1e-9)


def symbol_units(y, b):
    """Baseline quantizer in 'symbol units': q = floor(y/max * 2^b) == round(v), v = y/max*2^b - 0.5."""
    m = tf.stop_gradient(tf.cast(tf.cast(tf.reduce_max(y, axis=[1, 2, 3], keepdims=True), tf.float16), tf.float32))
    m = tf.maximum(m, 1e-6)
    return tf.clip_by_value(y / m, 0.0, 0.9999999) * (2.0 ** b) - 0.5


def bits_per_image(eb, v):
    return tf.reduce_sum(-tf.math.log(eb(v)), axis=[1, 2, 3]) / np.log(2.0)


def name(b, args):
    return 'b%i_%s_lambda%g%s' % (b, args.loss, args.lmbda, '_ft' if args.init == 'baseline' else '')


# ============================================================ training
def train(b, args):
    os.makedirs(OUTDIR, exist_ok=True)
    tf.random.set_seed(b)
    xtrain = load_images(args.train_dir)
    xtest = load_images(args.test_dir, args.n_test)
    if args.init == 'baseline':
        enc = keras.models.load_model(os.path.join(args.models_dir, 'encoder_1_%i.h5' % b), compile=False)
        dec = keras.models.load_model(os.path.join(args.models_dir, 'decoder_1_%i.h5' % b), compile=False)
    else:
        enc, dec = build_encoder(), build_decoder()
    eb = EntropyBottleneck(n3M1)
    eb(tf.zeros([1, w // 8, h // 8, n3M1]))
    steps = int(np.ceil(len(xtrain) / args.batch)) * args.epochs
    lr = (keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.01) if args.lr_decay == 'cosine'
          else args.lr)
    opt = keras.optimizers.Adam(lr)
    opt_eb = keras.optimizers.Adam(1e-3)          # the probability model has its own optimizer
    lam = tf.Variable(0.0 if args.eb_warmup > 0 else args.lmbda, trainable=False, dtype=tf.float32)
    variables = enc.trainable_variables + dec.trainable_variables
    ds = (tf.data.Dataset.from_tensor_slices(xtrain).shuffle(len(xtrain), reshuffle_each_iteration=True)
          .batch(args.batch).prefetch(tf.data.AUTOTUNE))
    half = 1.0 / 2 ** (b + 1)
    npix = float(w * h)

    @tf.function
    def step(x):
        with tf.GradientTape(persistent=True) as tape:
            y = enc(x, training=True)
            # baseline quantization proxy for the decoder (unchanged): uniform noise scaled by the batch max
            y_in = y + tf.reduce_max(y) * tf.random.uniform(tf.shape(y), -half, half)
            xr = dec(y_in, training=True)
            if args.loss == 'ssim':
                d = 0.9 * (1.0 - ssim_tf(x, xr)) + 0.1 * tf.reduce_mean(tf.abs(x - xr), axis=[1, 2, 3])
            else:
                d = tf.reduce_mean(tf.square(x - xr), axis=[1, 2, 3])
            # rate of the baseline b-bit symbols, with the same uniform-noise relaxation
            v = symbol_units(y, b)
            v_noisy = v + tf.random.uniform(tf.shape(v), -0.5, 0.5)
            bpp = bits_per_image(eb, v_noisy) / npix
            loss = tf.reduce_mean(d + lam * bpp)
            # the probability model only fits the latent distribution (negative log-likelihood)
            nll = tf.reduce_mean(bits_per_image(eb, tf.stop_gradient(v_noisy))) / npix
        grads = tape.gradient(loss, variables)
        opt.apply_gradients(zip(grads, variables))
        g_eb = tape.gradient(nll, eb.trainable_variables)
        opt_eb.apply_gradients(zip(g_eb, eb.trainable_variables))
        del tape
        return loss, tf.reduce_mean(bpp)

    @tf.function
    def test_step(x):
        y = enc(x, training=False)
        v = tf.round(symbol_units(y, b))
        m = tf.cast(tf.cast(tf.reduce_max(y, axis=[1, 2, 3], keepdims=True), tf.float16), tf.float32)
        y_hat = (v + 0.5) / (2.0 ** b) * m                          # baseline dequantization
        xr = dec(y_hat, training=False)
        return tf.reduce_mean(bits_per_image(eb, v)) / npix, tf.reduce_mean(ssim_tf(x, xr))

    nm = name(b, args)
    print('%s: %i train images, %i epochs, batch %i' % (nm, len(xtrain), args.epochs, args.batch), flush=True)

    # fit the probability model to the latents of the initial encoder, so that the rate term is meaningful from the start
    v_all = tf.constant(np.concatenate([symbol_units(enc(tf.constant(xtrain[i:i + 24]), training=False), b).numpy()
                                        for i in range(0, len(xtrain), 24)]))
    opt_pre = keras.optimizers.Adam(1e-2)

    @tf.function
    def eb_fit(v):
        with tf.GradientTape() as t:
            nll = tf.reduce_mean(bits_per_image(eb, v + tf.random.uniform(tf.shape(v), -0.5, 0.5))) / npix
        opt_pre.apply_gradients(zip(t.gradient(nll, eb.trainable_variables), eb.trainable_variables))
        return nll
    for it in range(args.eb_prefit):
        nll = eb_fit(v_all)
    if args.eb_prefit:
        print('%s: probability model fitted, initial rate estimate %.3f bpp' % (nm, float(nll)), flush=True)
    t0, hist = time.time(), []
    for ep in range(1, args.epochs + 1):
        if ep == args.eb_warmup + 1:
            lam.assign(args.lmbda)
        acc = [[float(t) for t in step(x)] for x in ds]
        if ep % args.log_every == 0 or ep == 1 or ep == args.epochs:
            l, tb = np.mean(acc, axis=0)
            eb_bpp, ts = [float(t) for t in test_step(tf.constant(xtest))]
            hist.append([ep, l, tb, eb_bpp, ts])
            print('%s epoch %i/%i loss=%.4f train_bpp=%.3f | test: est_bpp=%.3f SSIM=%.4f  (%.2f s/epoch)' %
                  (nm, ep, args.epochs, l, tb, eb_bpp, ts, (time.time() - t0) / ep), flush=True)
    enc.save(os.path.join(OUTDIR, 'encoder_%s.h5' % nm))
    dec.save(os.path.join(OUTDIR, 'decoder_%s.h5' % nm))
    json.dump({'b': b, 'lambda': args.lmbda, 'loss': args.loss, 'epochs': args.epochs, 'init': args.init,
               'name': nm, 'history': hist},
              open(os.path.join(OUTDIR, nm + '.json'), 'w'))


# ============================================================ baseline compression (algorithm of CNNImageCodec.py)
def compress(enc, dec, xtest, b, tagname):
    from RangeCoder import ArithmeticEncoder, ArithmeticDecoder
    bindir = os.path.join(ARGS.out_dir, 'bin_rdloss')
    os.makedirs(bindir, exist_ok=True)
    y = enc.predict(xtest, verbose=0)
    A = 2 ** b
    bpp, yq = np.zeros(len(xtest)), np.zeros_like(y)
    for i in range(len(xtest)):
        m = np.float32(np.float16(y[i].max()))
        q = np.floor(np.clip(y[i] / m, 0, 0.9999999) * A).astype(np.int64)
        fn = os.path.join(bindir, '%s_%i.bin' % (tagname, i))
        freqs = np.ones((A * n3M1, A + 1), np.int64); freqs[:, A] = A
        with open(fn, 'wb') as out:
            e = ArithmeticEncoder(16, out); hist = 0
            for (_, _, c), s in np.ndenumerate(q):
                ctx = n3M1 * hist + c
                e.write(freqs[ctx], int(s), A); freqs[ctx, s] += 1; freqs[ctx, A] += 1; hist = int(s)
            e.finish()
        freqs = np.ones((A * n3M1, A + 1), np.int64); freqs[:, A] = A
        cum = np.zeros(A + 1, np.int64)
        qd = np.zeros_like(q)
        with open(fn, 'rb') as inp:
            d = ArithmeticDecoder(16, inp); hist = 0
            for (k, l, c), _ in np.ndenumerate(qd):
                ctx = n3M1 * hist + c
                cum[1:] = np.cumsum(freqs[ctx, :A])
                s = d.read(freqs[ctx], cum, A)
                freqs[ctx, s] += 1; freqs[ctx, A] += 1; qd[k, l, c] = s; hist = s
        assert np.array_equal(q, qd), 'arithmetic decoder mismatch'
        bpp[i] = os.path.getsize(fn) * 8 / (w * h)
        yq[i] = (qd + 0.5) / A * m
    rec = np.clip(dec.predict(yq, verbose=0), 0, 1)
    return bpp, rec, np.array([ssim_rgb(xtest[i], rec[i]) for i in range(len(xtest))])


def jpeg_at_bpp(x, target_bpp, fn):
    img = Image.fromarray((x * 255).astype('uint8'), 'RGB')
    best = None
    for qf in range(101):
        img.save(fn, 'JPEG', quality=qf)
        bpp = os.path.getsize(fn) * 8 / (w * h)
        if best is None or abs(bpp - target_bpp) < abs(best[1] - target_bpp):
            best = (qf, bpp)
    img.save(fn, 'JPEG', quality=best[0])
    xd = np.asarray(Image.open(fn).convert('RGB'), np.float32) / 255.0
    return best[1], ssim_rgb(x, xd), xd


# ============================================================ evaluation
def rd_envelope(r, q):
    """Drop dominated points (more bits and no higher quality); returns rates/qualities sorted by rate."""
    out, best = [], -np.inf
    for a, s in sorted(zip(r, q)):
        if s > best:
            out.append((a, s)); best = s
    return np.array([p[0] for p in out]), np.array([p[1] for p in out])


def bd_pchip(R1, Q1, R2, Q2, mode=0):
    """BD metrics with monotone piecewise-cubic (PCHIP) interpolation instead of the cubic fit of bj_delta.
    mode 0: BD-quality (average quality gain); mode 1: BD-rate in % (negative = fewer bits)."""
    from scipy.interpolate import PchipInterpolator
    R1, Q1 = rd_envelope(R1, Q1); R2, Q2 = rd_envelope(R2, Q2)
    if min(len(R1), len(R2)) < 2:
        return float('nan')
    if mode == 0:
        x1, y1, x2, y2 = np.log(R1), Q1, np.log(R2), Q2
    else:
        x1, y1, x2, y2 = Q1, np.log(R1), Q2, np.log(R2)
    lo, hi = max(x1.min(), x2.min()), min(x1.max(), x2.max())
    if hi <= lo:
        return float('nan')
    d = (PchipInterpolator(x2, y2).integrate(lo, hi) - PchipInterpolator(x1, y1).integrate(lo, hi)) / (hi - lo)
    return float(d) if mode == 0 else float((np.exp(d) - 1) * 100)


def config_label(c):
    lbl = ('новый лосс (SSIM + %g·bpp)' % c['lambda']) if c['loss'] == 'ssim' else (
        'MSE' + (' + %g·bpp' % c['lambda'] if c['lambda'] else ''))
    return lbl + (', дообучение' if c.get('init') == 'baseline' else ', с нуля')


def evaluate(args):
    from matplotlib import pyplot as plt
    from bj_delta import bj_delta
    jpgdir = os.path.join(args.out_dir, 'jpg_rdloss')
    os.makedirs(jpgdir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    xtest = load_images(args.test_dir, args.n_test)
    report = []
    P = lambda s='': (print(s, flush=True), report.append(s))
    load = lambda f: keras.models.load_model(f, compile=False)

    # all trained configurations, grouped by (loss, lambda, init)
    cfgs = {}
    for f in sorted(glob.glob(os.path.join(OUTDIR, '*.json'))):
        c = json.load(open(f))
        c.setdefault('init', 'scratch'); c.setdefault('name', os.path.basename(f)[:-5])
        cfgs.setdefault((c['loss'], c['lambda'], c['init']), {})[c['b']] = c
    if not cfgs:
        sys.exit('No trained models in %s' % OUTDIR)

    AE = {}
    for b in (1, 2, 3, 4):
        AE[b] = compress(load(os.path.join(args.models_dir, 'encoder_1_%i.h5' % b)),
                         load(os.path.join(args.models_dir, 'decoder_1_%i.h5' % b)), xtest, b, 'ae_b%i' % b)
        print('b=%i done' % b, flush=True)
    RES = {}
    for key, per_b in cfgs.items():
        RES[key] = {}
        for b, c in sorted(per_b.items()):
            nm = c['name']
            RES[key][b] = compress(load(os.path.join(OUTDIR, 'encoder_%s.h5' % nm)),
                                   load(os.path.join(OUTDIR, 'decoder_%s.h5' % nm)), xtest, b, nm)
            print('%s done' % nm, flush=True)

    # main = SSIM-loss configuration (if several - the first), controls = the rest
    keys = sorted(RES, key=lambda k: (k[0] != 'ssim', k[2] != 'baseline', -k[1]))
    main = keys[0]
    JP = {}
    for key in keys:
        lbl = config_label(cfgs[key][min(cfgs[key])])
        for b in sorted(RES[key]):
            bpp, rec, q = RES[key][b]
            P('\n### %s, b = %i' % (lbl, b))
            P('| i | AE bpp | AE Q | bpp | Q | JPEGbpp | JPEGQ |'); P('|---|---:|---:|---:|---:|---:|---:|')
            jb, jq, ji = [], [], []
            for i in range(len(xtest)):
                b_, q_, xd = jpeg_at_bpp(xtest[i], bpp[i], os.path.join(jpgdir, '%s_%i.jpeg' % (cfgs[key][b]['name'], i)))
                jb.append(b_); jq.append(q_); ji.append(xd)
                P('| %i | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |' % (i, AE[b][0][i], AE[b][2][i], bpp[i], q[i], b_, q_))
            if key == main:
                JP[b] = (np.array(jb), np.stack(ji), np.array(jq))
            P('| **Среднее** | **%.3f** | **%.3f** | **%.3f** | **%.3f** | **%.3f** | **%.3f** |' %
              (AE[b][0].mean(), AE[b][2].mean(), bpp.mean(), q.mean(), np.mean(jb), np.mean(jq)))

    P('\n### Средние значения')
    P('| Кодек | ' + ' | '.join('b=%i bpp / SSIM' % b for b in (1, 2, 3, 4)) + ' |'); P('|---|' + '---:|' * 4)
    P('| AE (базовый) | ' + ' | '.join('%.3f / %.4f' % (AE[b][0].mean(), AE[b][2].mean()) for b in (1, 2, 3, 4)) + ' |')
    for key in keys:
        P('| %s | ' % config_label(cfgs[key][min(cfgs[key])]) + ' | '.join(
            ('%.3f / %.4f' % (RES[key][b][0].mean(), RES[key][b][2].mean())) if b in RES[key] else '—'
            for b in (1, 2, 3, 4)) + ' |')

    curve = lambda R: ([R[b][0].mean() for b in (1, 2, 3, 4)], [R[b][2].mean() for b in (1, 2, 3, 4)])
    ab, aq = curve(AE)
    full = [k for k in keys if len(RES[k]) == 4]
    P('')
    for key in full:
        nb, nq = curve(RES[key]); lbl = config_label(cfgs[key][1])
        tagline = 'новый vs AE' if key == main else '%s vs AE' % lbl
        P('BD-SSIM (%s) = %+.4f' % (tagline, bj_delta(ab, aq, nb, nq, mode=0)))
        P('BD-Rate (%s) = %+.2f %%' % (tagline, bj_delta(ab, aq, nb, nq, mode=1)))
        P('BD-SSIM PCHIP (%s) = %+.4f' % (tagline, bd_pchip(ab, aq, nb, nq, mode=0)))
        P('BD-Rate PCHIP (%s) = %+.2f %%' % (tagline, bd_pchip(ab, aq, nb, nq, mode=1)))
    if main in full:
        nb, nq = curve(RES[main])
        for key in full:
            if key != main:
                cb, cq = curve(RES[key])
                P('Вклад лосса: BD-SSIM (новый vs %s) = %+.4f' % (config_label(cfgs[key][1]), bj_delta(cb, cq, nb, nq, mode=0)))
                P('Вклад лосса: BD-Rate (новый vs %s) = %+.2f %%' % (config_label(cfgs[key][1]), bj_delta(cb, cq, nb, nq, mode=1)))
        jb = [JP[b][0].mean() for b in (1, 2, 3, 4)]; jq = [JP[b][2].mean() for b in (1, 2, 3, 4)]
        P('BD-SSIM (новый vs JPEG) = %+.4f' % bj_delta(jb, jq, nb, nq, mode=0))
    res_md = os.path.join(args.out_dir, 'rdloss_results.md')
    open(res_md, 'w').write('\n'.join(report) + '\n')
    fig_rd = os.path.join(args.fig_dir, 'rd-performance-rdloss.png')
    fig_vis = os.path.join(args.fig_dir, 'visual-comparison-rdloss.png')

    plt.figure(figsize=(10, 6))
    if len(JP) == 4:
        plt.plot([JP[b][0].mean() for b in (1, 2, 3, 4)], [JP[b][2].mean() for b in (1, 2, 3, 4)],
                 label='JPEG', color='blue', linewidth=2, marker='o')
    plt.plot(ab, aq, label='AE (базовый, MSE)', color='red', linewidth=2, marker='o')
    colors = iter(['green', 'gray', 'orange', 'purple', 'brown'])
    for key in keys:
        bs = sorted(RES[key])
        plt.plot([RES[key][b][0].mean() for b in bs], [RES[key][b][2].mean() for b in bs],
                 label=config_label(cfgs[key][bs[0]]), color=next(colors), linewidth=2, marker='o',
                 linestyle='-' if key == main else '--')
    plt.xlabel('bpp', fontsize=12); plt.ylabel('SSIM', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7); plt.legend(fontsize=10)
    plt.savefig(fig_rd, dpi=300, bbox_inches='tight'); plt.close()

    if 2 in RES[main] and 2 in JP:
        n = 5
        rows = [('RAW', xtest, None, None), ('AE', AE[2][1], AE[2][0], AE[2][2]),
                ('New', RES[main][2][1], RES[main][2][0], RES[main][2][2]), ('JPEG', JP[2][1], JP[2][0], JP[2][2])]
        plt.figure(figsize=(3 * n, 12.5))
        for ri, (nm, imgs, bpps, qs) in enumerate(rows):
            for i in range(n):
                ax = plt.subplot(len(rows), n, ri * n + i + 1)
                if bpps is not None:
                    ax.set_title('Q=%.2f bpp=%.2f' % (qs[i], bpps[i]), fontsize=10)
                if i == 0:
                    ax.text(-60, 64, nm)
                plt.imshow(imgs[i], interpolation='nearest'); plt.axis(False)
        plt.savefig(fig_vis, dpi=150, bbox_inches='tight'); plt.close()
    print('\nSaved: %s, %s, %s' % (res_md, fig_rd, fig_vis))


# ============================================================ orchestration
def gpu_count():
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
        return sum(1 for l in out.splitlines() if l.startswith('GPU'))
    except Exception:
        return 0


def run_all(args):
    ngpu = max(1, gpu_count())
    common = ['--lmbda', str(args.lmbda), '--loss', args.loss, '--epochs', str(args.epochs), '--batch', str(args.batch),
              '--lr', str(args.lr), '--log-every', str(args.log_every), '--init', args.init,
              '--lr-decay', args.lr_decay, '--eb-warmup', str(args.eb_warmup), '--eb-prefit', str(args.eb_prefit),
              '--n-test', str(args.n_test), '--train-dir', args.train_dir, '--test-dir', args.test_dir,
              '--models-dir', args.models_dir, '--out-dir', args.out_dir, '--fig-dir', args.fig_dir]
    os.makedirs(args.out_dir, exist_ok=True)
    order = [b for b in (4, 1, 3, 2) if b in args.bits]   # balance: (4,3) and (1,2) are similar in cost
    procs = []
    for g in range(ngpu):
        bits = order[g::ngpu]
        if not bits:
            continue
        cmd = [sys.executable, os.path.abspath(__file__), 'train', '--gpu', str(g), '--bits'] + [str(b) for b in bits] + common
        logname = os.path.join(args.out_dir, 'train_rdloss_gpu%i.log' % g)
        log = open(logname, 'w')
        print('GPU %i: b=%s -> %s' % (g, bits, logname), flush=True)
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    if any(p.wait() for p, _ in procs):
        sys.exit('Training failed, see %s' % os.path.join(args.out_dir, 'train_rdloss_gpu*.log'))
    subprocess.run([sys.executable, os.path.abspath(__file__), 'eval'] + common, check=True)


if __name__ == '__main__':
    if ARGS.mode == 'all':
        run_all(ARGS)
    elif ARGS.mode == 'train':
        for bb in ARGS.bits:
            train(bb, ARGS)
    else:
        evaluate(ARGS)
