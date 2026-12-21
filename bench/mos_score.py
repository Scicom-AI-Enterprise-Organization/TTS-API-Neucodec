"""MOS of TTS outputs with SOTA-MOS (github.com/Scicom-AI-Enterprise-Organization/SOTA-MOS), offline on a local GPU.

Scores the wav trees bench/native_cer.py writes (<wav-root>/<label>/<id>_<k>.wav, the bench/evalset.py lines, k
samples each) and compares labels: mean MOS, per language group, and the paired difference per eval line (the mean
over its k samples on each side, so sampling noise averages out before the pair is taken) with a bootstrap 95% CI.

  python bench/mos_score.py --sotamos /work/sota-mos --system <HighRateMOS-VoiceMOS2025>/model/system.json \
      --wav-root /work/cer-wavs --labels prod,fused --out /work/mos.json

SOTA-MOS loads its SSL backbones by name, so run it with HF_HOME at the seeded cache and HF_HUB_OFFLINE=1.
"""
import argparse, glob, json, os, random, statistics, sys, time


def boot_ci(diffs, n=10000, seed=0):
    rnd = random.Random(seed)
    means = sorted(statistics.mean(rnd.choices(diffs, k=len(diffs))) for _ in range(n))
    return round(means[int(0.025 * n)], 4), round(means[int(0.975 * n)], 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sotamos', required=True, help='SOTA-MOS checkout (for the sotamos package)')
    ap.add_argument('--system', required=True, help='model/system.json of Scicom-intl/HighRateMOS-VoiceMOS2025')
    ap.add_argument('--wav-root', default='/work/cer-wavs')
    ap.add_argument('--labels', required=True, help='comma-separated subdirectories of --wav-root; the first is the reference')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.sotamos)
    import torch
    from sotamos.predict import SystemScorer, load_audio

    scorer = SystemScorer(a.system, 'cuda')
    labels = a.labels.split(',')
    scores = {}
    for label in labels:
        wavs = sorted(glob.glob(os.path.join(a.wav_root, label, '*.wav')))
        t0 = time.time()
        with torch.inference_mode():
            scores[label] = {os.path.basename(w)[:-4]: round(float(scorer(*load_audio(w))), 4) for w in wavs}
        print(f'{label}: {len(wavs)} clips in {time.time() - t0:.0f} s, mean MOS {statistics.mean(scores[label].values()):.3f}', flush=True)

    def by_line(label):
        lines = {}
        for clip, m in scores[label].items():
            lines.setdefault(clip.rsplit('_', 1)[0], []).append(m)
        return {k: statistics.mean(v) for k, v in lines.items()}

    report = {'system': a.system, 'labels': {}, 'scores': scores}
    for label in labels:
        v = list(scores[label].values())
        groups = {}
        for clip, m in scores[label].items():
            groups.setdefault(clip.split('_')[0], []).append(m)
        report['labels'][label] = {'n': len(v), 'mos_mean': round(statistics.mean(v), 4),
                                   'mos_median': round(statistics.median(v), 4),
                                   'mos_stdev': round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                                   'by_group': {g: round(statistics.mean(x), 4) for g, x in sorted(groups.items())}}
    ref = by_line(labels[0])
    for label in labels[1:]:
        other = by_line(label)
        common = sorted(set(ref) & set(other))
        diffs = [other[k] - ref[k] for k in common]
        report['labels'][label]['vs_' + labels[0]] = {
            'lines': len(common), 'mean_diff': round(statistics.mean(diffs), 4), 'ci95': boot_ci(diffs),
            'lines_better': sum(d > 0 for d in diffs), 'lines_worse': sum(d < 0 for d in diffs)}
    for label, r in report['labels'].items():
        print(label, json.dumps(r), flush=True)
    json.dump(report, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
