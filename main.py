import json, os, math, bisect

IN = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
OUT = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')


def med(a):
    a = sorted(a); n = len(a)
    return (a[n // 2] + a[(n - 1) // 2]) / 2 if n else 0.0


def floor_split(y, t):
    """Threshold separating low inactive floor readings from active ones (None if no floor)."""
    s = sorted(y); n = len(s)
    gaps = sorted(((s[i + 1] - s[i], i) for i in range(n - 1) if n - 1 - i >= 4 and s[i + 1] - s[i] > 0.15), reverse=True)
    for g, i in gaps[:5]:
        lo, hi = med(s[:i + 1]), med(s[i + 1:])
        thr = (s[i] + s[i + 1]) / 2
        if hi - lo < 0.45:
            continue
        up = [y[k] >= thr for k in range(n)]
        # the active cluster comes in runs, not as isolated (glitch) readings
        runs = sum(1 for k in range(n) if up[k] and ((k and up[k - 1]) or (k + 1 < n and up[k + 1])))
        if runs < max(4, sum(up) / 2):
            continue
        hi_t = [t[k] for k in range(n) if up[k]]
        inside = sum(1 for k in range(n) if not up[k] and hi_t[0] < t[k] < hi_t[-1])
        # lows interleaved with active readings are floor readings; a low block only before/after the
        # active readings could be a genuine low regime, so then demand a wide value gap and a large ratio
        if inside >= 3 or (inside and g >= 0.35) or (g >= 0.35 and hi - lo >= 0.75):
            return thr
        return None
    return None


def classify(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]
    thr = floor_split(y, t)
    act = [i for i in range(n) if thr is None or y[i] >= thr]
    # glitches during active periods: low readings with active neighbours on both sides
    gl_low = {i for i in range(1, n - 1) if thr is not None and y[i] < thr and y[i - 1] >= thr and y[i + 1] >= thr}
    nact = len(act) + len(gl_low)
    if nact < 15 or t[act[-1]] - t[act[0]] < 14:
        return 'insufficient_data', None
    # high glitches among actives: deviate from both left and right neighbourhood medians
    ya = [y[i] for i in act]; ta = [t[i] for i in act]; m = len(act)
    d1 = [abs(ya[k + 1] - ya[k]) for k in range(m - 1)]
    sig = max(med(d1) / 0.954, 0.004)
    good = []
    for k in range(m):
        L = ya[max(0, k - 3):k]; R = ya[k + 1:k + 4]
        if L and R:
            dl, dr = ya[k] - med(L), ya[k] - med(R)
            if dl * dr > 0 and min(abs(dl), abs(dr)) > max(0.2, 6 * sig):
                continue
        good.append(k)
    # restart transients: after floor readings / long silent gaps, drop early readings that sit above what follows
    restart = []
    for k in range(m):
        i = act[k]
        prev_floor = i > 0 and thr is not None and y[i - 1] < thr and i - 1 not in gl_low
        if k == 0 or (prev_floor and ta[k] - ta[k - 1] >= 1) or ta[k] - ta[k - 1] > 7:
            restart.append(ta[k])
    tg = [ta[k] for k in good]
    drop = set()
    for r in restart:
        p, q = bisect.bisect_left(tg, r + 2.5), bisect.bisect_left(tg, r + 12)
        if q - p < 3:
            continue
        ref = med([ya[good[u]] for u in range(p, q)]) + max(0.03, 2 * sig)
        for u in range(bisect.bisect_left(tg, r), p):
            if ya[good[u]] > ref:
                drop.add(good[u])
    keep = [k for k in good if k not in drop]
    T = [ta[k] for k in keep]; Y = [ya[k] for k in keep]
    # rule C: a clear upward departure only at the very end, 2..5 elevated readings
    c = 0
    for q in range(2, 6):
        base = Y[max(0, len(Y) - q - 12):len(Y) - q]
        if len(base) < 6:
            break
        b0 = med(base); dl = max(0.1, 5 * sig)
        if all(z > b0 + dl for z in Y[-q:]) and Y[-q - 1] < b0 + dl / 2:
            c = q
    if c:
        tf = T[-c]
        tp = max(x for x in ta if x < tf)
        earlier = [med(Y[k:k + 5]) for k in range(0, len(Y) - c - 5)]
        floors_between = thr is not None and any(tp < t[i] < tf and y[i] < thr for i in range(n))
        if ta[-1] - (tp + tf) / 2 < 7 and not floors_between and med(Y[-c:]) > max(earlier or [-1e9]) + 0.05:
            r = shape(T[:-c], Y[:-c], sig, ta)
            return r if r[0] != 'no_change' else ('insufficient_data', None)
    return shape(T, Y, sig, ta)


def shape(T, Y, sig, ta):
    # bin into ~daily medians
    span = T[-1] - T[0]
    w = max(1.0, span / 300)
    bins = {}
    for x, z in zip(T, Y):
        bins.setdefault(int((x - T[0]) / w), []).append((x, z))
    bt, by = [], []
    for k in sorted(bins):
        b = bins[k]
        bt.append(med([p[0] for p in b])); by.append(med([p[1] for p in b]))
    return seg_decide(bt, by, sig, ta, T, Y)


def segment(by, pen, minlen=2):
    m = len(by)
    P = [0.0]; Q = [0.0]
    for z in by:
        P.append(P[-1] + z); Q.append(Q[-1] + z * z)
    def cost(a, b):
        s = P[b] - P[a]; return Q[b] - Q[a] - s * s / (b - a)
    F = [0.0] + [1e18] * m; arg = [0] * (m + 1)
    for b in range(1, m + 1):
        for a in range(0, b - minlen + 1):
            if a and a < minlen:
                continue
            c = F[a] + cost(a, b) + pen
            if c < F[b]:
                F[b] = c; arg[b] = a
    cuts = []; b = m
    while b > 0:
        cuts.append((arg[b], b)); b = arg[b]
    return cuts[::-1]


def wmed(pairs):
    pairs = sorted(pairs); tot = sum(w for _, w in pairs); c = 0
    for x, w in pairs:
        c += w
        if c >= tot / 2:
            return x


def seg_decide(bt, by, sig, ta, T, Y):
    m = len(by)
    d = [abs(by[k + 1] - by[k]) for k in range(m - 1)]
    s = max(med(d) / 0.954, 0.004)
    segs = segment(by, 6 * s * s * math.log(m + 2))
    lev = [med(by[a:b]) for a, b in segs]
    def ok(tc):
        pre = [x for x in ta if x < tc]; post = [x for x in ta if x >= tc]
        return len(pre) >= 6 and pre[-1] - pre[0] >= 10 and len(post) >= 7 and post[-1] - post[0] >= 14
    for j in range(1, len(segs)):
        a, b = segs[j]
        B = wmed([(lev[i], segs[i][1] - segs[i][0]) for i in range(j)])
        R = max([lev[i] for i in range(j) if segs[i][1] - segs[i][0] >= 3] or [B])
        if lev[j] - B < max(0.06, 3 * s):
            continue
        post = by[a:]
        P = max([med(post[k:k + 3]) for k in range(max(1, len(post) - 2))] + [lev[j]])
        # onset by walking back over segments that already sit well above the baseline
        j0 = j
        while j0 + 1 < len(segs) and lev[j0] < B + 0.5 * (P - B):
            j0 += 1
        while j0 > j and lev[j0 - 1] > B + 0.2 * (P - B):
            j0 -= 1
        a0 = segs[j0][0]
        on = (bt[a0 - 1] + bt[a0]) / 2
        # thirds of the post-onset period
        D = bt[-1] - on
        th = [[z for x, z in zip(bt, by) if on + D * q / 3 <= x <= on + D * (q + 1) / 3] for q in range(3)]
        E = med(th[2]) if th[2] else by[-1]
        el, pk = E - B, P - B
        if el < 0.5 * pk:
            hiq = [x for x, z in zip(T, Y) if x >= on and z > B + 0.5 * pk]
            if pk >= max(0.12, 5 * s) and P - R >= 0.05 and ok(on) and len(hiq) >= 3 and hiq[-1] - hiq[0] >= 1:
                return 'spike_recovery', ramp_onset(bt, by, a0, P)
            continue
        if el < max(0.075, 4 * s) or E - R < 0.03:
            continue
        mid = med(th[1]) if th[1] else E
        se = 1.25 * s * math.sqrt(1 / max(1, len(th[2])) + 1 / max(1, len(th[1])))
        hx = [(x, z) for x, z in zip(bt, by) if x >= on + D / 2]
        ts_ = 0.0
        if len(hx) >= 4:
            mx = sum(p[0] for p in hx) / len(hx); mz = sum(p[1] for p in hx) / len(hx)
            sxx = sum((p[0] - mx) ** 2 for p in hx)
            b1 = sum((p[0] - mx) * (p[1] - mz) for p in hx) / sxx
            res = sum((p[1] - mz - b1 * (p[0] - mx)) ** 2 for p in hx) / max(1, len(hx) - 2)
            ts_ = b1 / math.sqrt(res / sxx + 1e-12)
            inc = b1 * D / 2
        else:
            inc = 0.0
        isr = (E - mid > max(0.08 * el, 3 * se)) or (ts_ > 3 and inc > 0.08 * el and E - mid > 0.04 * el)
        if isr:
            lo = segs[j - 1][0] + 1
            tm = (bt[lo] + bt[a0]) / 2
            lo = next(k for k in range(lo, a0 + 1) if bt[k] >= tm)
            # consensus of a global and a local hinge fit and the segment onset
            on = med([hinge(bt, by, lo, a0, 0), hinge(bt, by, lo, a0, 30), on])
            lab = 'sustained_rise'
        else:
            lab = 'step_stable'
        if ok(on):
            if lab == 'step_stable':
                on = ramp_onset(bt, by, a0, P)
            return lab, on
        # a late, still-high end whose walk-back onset leaves too little after it: try a rise from the last baseline segment
        jb = max([i for i in range(j) if lev[i] <= B + max(2 * s, 0.03)] or [0])
        on2 = hinge(bt, by, segs[jb][0] + 1, a0, 0)
        mid2 = [z for x, z in zip(bt, by) if on2 <= x < bt[a0]]
        if ok(on2) and el >= 0.7 * pk and mid2 and med(mid2) > B + s:
            return 'sustained_rise', on2
    return 'no_change', None


def ramp_onset(bt, by, a0, P):
    """Refine a step/spike onset near bin a0: linear ramp (c + D*clip((t-t0)/(t1-t0))) versus
    two jumps (an operating-level plateau, then the real jump). Returns the onset time."""
    tp = max(range(a0, len(by)), key=lambda k: (by[k] >= P - 0.02, -k))  # first bin near the peak
    W = [(x, z) for x, z in zip(bt, by) if bt[a0] - 20 <= x <= max(bt[tp], bt[a0]) + 3]
    xs = [p[0] for p in W]; zs = [p[1] for p in W]; n = len(W)
    cand = sorted(set(xs[:-1] + [(xs[k] + xs[k + 1]) / 2 for k in range(n - 1)]))
    cand = [c for c in cand if c <= bt[a0]]
    best = None
    for i, t0 in enumerate(cand):
        for t1 in cand[i:]:
            r = [(0.0 if x <= t0 else 1.0) if t1 == t0 else min(1.0, max(0.0, (x - t0) / (t1 - t0))) for x in xs]
            sr = sum(r); srr = sum(q * q for q in r); sz = sum(zs); srz = sum(q * z for q, z in zip(r, zs))
            det = n * srr - sr * sr
            if det <= 1e-12:
                continue
            D = (n * srz - sr * sz) / det; c = (sz - D * sr) / n
            e = sum((z - c - D * q) ** 2 for q, z in zip(r, zs))
            if best is None or e < best[0]:
                best = (e, t0)
    if best is None:
        return (bt[a0 - 1] + bt[a0]) / 2
    eR, on = best
    # two jumps: levels L0 | M | H with breaks between bins
    pre = [0.0]; pre2 = [0.0]
    for z in zs:
        pre.append(pre[-1] + z); pre2.append(pre2[-1] + z * z)
    def sse(a, b):
        if b <= a:
            return 0.0
        s = pre[b] - pre[a]; return pre2[b] - pre2[a] - s * s / (b - a)
    eC = None
    for u in range(1, n - 1):
        for v in range(u + 2, n):
            if xs[v] > bt[a0] + 0.01 or xs[v - 1] - xs[u] < 2:
                continue
            m0 = (pre[u]) / u; m1 = (pre[v] - pre[u]) / (v - u); m2 = (pre[n] - pre[v]) / (n - v)
            if not (m0 < m1 < m2):
                continue
            e = sse(0, u) + sse(u, v) + sse(v, n)
            if eC is None or e < eC[0]:
                eC = (e, (xs[v - 1] + xs[v]) / 2)
    if eC and eC[0] < 0.6 * eR:
        return eC[1]
    return on


def hinge(bt, by, lo, hi, hw):
    """Best t0 for y = c + p*u + q*u^2 (p >= 0), u = max(0, t - t0), on bins from index lo-1 on, t0 near bins lo..hi."""
    X = bt[lo - 1:]; Z = by[lo - 1:]
    if hw:
        X, Z = zip(*[(x, z) for x, z in zip(X, Z) if x <= bt[hi] + hw])
    cand = sorted(set([bt[k] for k in range(lo - 1, hi)] + [(bt[k - 1] + bt[k]) / 2 for k in range(lo, hi + 1)]))
    bf = None
    for t0 in cand:
        S = [[0.0] * 3 for _ in range(3)]; r = [0.0] * 3
        for x, z in zip(X, Z):
            u = max(0.0, x - t0); f = (1.0, u, u * u)
            for i in range(3):
                r[i] += f[i] * z
                for j in range(3):
                    S[i][j] += f[i] * f[j]
        s2 = solve3([[S[0][0], S[0][2], 0], [S[2][0], S[2][2], 0], [0, 0, 1]], [r[0], r[2], 0])
        fits = []
        if s2:
            fits.append((s2[0], 0.0, s2[1]))
        sol = solve3(S, r)
        if sol and sol[1] >= 0:
            fits.append(sol)
        for sol in fits:
            e = sum((z - sol[0] - sol[1] * max(0.0, x - t0) - sol[2] * max(0.0, x - t0) ** 2) ** 2 for x, z in zip(X, Z))
            if bf is None or e < bf[0]:
                bf = (e, t0)
    if not bf:
        return (bt[hi - 1] + bt[hi]) / 2
    return bf[1]


def solve3(A, b):
    M = [A[i][:] + [b[i]] for i in range(3)]
    for c in range(3):
        p = max(range(c, 3), key=lambda i: abs(M[i][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for i in range(3):
            if i != c:
                f = M[i][c] / M[c][c]
                for j in range(c, 4):
                    M[i][j] -= f * M[c][j]
    return [M[i][3] / M[i][i] for i in range(3)]


def main():
    for f in sorted(os.listdir(IN)):
        if not f.endswith('.in'):
            continue
        d = json.loads(open(os.path.join(IN, f), encoding='utf-8').read())
        t = d['timestamps']
        try:
            lab, on = classify(t, d['values'])
            if on is not None:
                on = round(min(max(on, t[0]), t[-1]), 4)
        except Exception:
            lab, on = 'no_change', None
        open(os.path.join(OUT, f[:-3] + '.out'), 'w', encoding='utf-8').write(json.dumps({'label': lab, 'onset_time': on}) + '\n')


if __name__ == '__main__':
    main()
