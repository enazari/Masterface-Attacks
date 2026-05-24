"""
Threshold calculation for face verification.

Computes three thresholds matching the paper's terminology:
- far001_from_below (τ↓): closest threshold with FAR ≤ 0.001 (conservative).
- far001_from_above (τ↑): closest threshold with FAR ≥ 0.001 (permissive).
- best_acc: threshold with highest pairwise accuracy.
"""
import numpy as np
from masterface.metrics.general import EvaluationMetrics


class ThresholdCalculator:
    """Handles threshold calculations for face matching."""

    def __init__(self, X_train, distance_func, middle_threshold=None,
                 X_test=None, X_10fold=None, fold_sizes=None):
        """
        Args:
            X_train: Training pairs (matching first half, mismatching second half).
            distance_func: Distance function.
            middle_threshold: Initial middle threshold (optional).
            X_test: Test pairs (optional, train/test mode).
            X_10fold: All 10 folds concatenated (optional, 10-fold mode).
            fold_sizes: Size of each fold for splitting X_10fold.
        """
        self.X_train = X_train
        self.X_test = X_test
        self.X_10fold = X_10fold
        self.fold_sizes = fold_sizes
        self.distance_func = distance_func
        self.middle_threshold = middle_threshold

        # Train/test mode: full threshold sweep
        self.acc_stack = []
        self.far_stack = []
        self.frr_stack = []
        self.thresh_stack = []
        self.test_acc_stack = []

        # Train/test mode: chosen thresholds
        self.threshold_far001_from_below = None
        self.threshold_far001_from_above = None
        self.threshold_best_acc = None

        # 10-fold mode: per-fold results and averages
        self.fold_results = []

        self.avg_threshold_far001_from_below = None
        self.avg_accuracy_far001_from_below = None
        self.avg_far_far001_from_below = None
        self.avg_frr_far001_from_below = None

        self.avg_threshold_far001_from_above = None
        self.avg_accuracy_far001_from_above = None
        self.avg_far_far001_from_above = None
        self.avg_frr_far001_from_above = None

        self.avg_threshold_best_acc = None
        self.avg_accuracy_best_acc = None
        self.avg_far_best_acc = None
        self.avg_frr_best_acc = None

    # ------------------------------------------------------------------
    # Train/test mode
    # ------------------------------------------------------------------

    def obtain_threshold(self):
        """Pick a midpoint between same-pair and diff-pair mean distances."""
        data = self.X_train.reshape(-1, 2, self.X_train.shape[-1])
        same_diff_point = int(len(data) / 2)
        sames = [self.distance_func(d[0], d[1]) for d in data[:same_diff_point]]
        diffs = [self.distance_func(d[0], d[1]) for d in data[same_diff_point:]]
        self.middle_threshold = (sum(sames) / len(sames) + sum(diffs) / len(diffs)) / 2

    def calc_metrics_in_a_stack(self):
        """Sweep thresholds around the middle threshold."""
        pairs = self.X_train.reshape(-1, 2, self.X_train.shape[-1])
        threshes = np.linspace(start=self.middle_threshold * 0.5,
                               stop=self.middle_threshold * 1.5, num=10_000)
        threshes = np.append(threshes, self.middle_threshold)

        test_pairs = None
        if self.X_test is not None:
            test_pairs = self.X_test.reshape(-1, 2, self.X_test.shape[-1])

        acc_stack, far_stack, frr_stack, thresh_stack, test_acc_stack = [], [], [], [], []
        for t in threshes:
            acc, far, frr = self.calc_metrics(pairs, t)
            acc_stack.append(acc)
            far_stack.append(far)
            frr_stack.append(frr)
            thresh_stack.append(t)
            if test_pairs is not None:
                test_acc, _, _ = self.calc_metrics(test_pairs, t)
                test_acc_stack.append(test_acc)
            else:
                test_acc_stack.append(None)

        self.acc_stack = acc_stack
        self.far_stack = far_stack
        self.frr_stack = frr_stack
        self.thresh_stack = thresh_stack
        self.test_acc_stack = test_acc_stack

    def obtain_best_001_far(self):
        """Locate the three thresholds in the swept stack."""
        results = {
            'thresholds': self.thresh_stack,
            'accuracies': self.acc_stack,
            'fars': self.far_stack,
            'frrs': self.frr_stack,
        }
        fb_thresh, _, _, _ = self._find_far001_from_below(results)
        fa_thresh, _, _, _ = self._find_far001_from_above(results)
        ba_thresh, _, _, _ = self._find_best_accuracy_threshold(results)
        self.threshold_far001_from_below = fb_thresh
        self.threshold_far001_from_above = fa_thresh
        self.threshold_best_acc = ba_thresh

    def calc_metrics(self, pairs, thresh):
        """Accuracy / FAR / FRR for one threshold."""
        tp, fp, tn, fn = self.metrics(pairs, thresh)
        return (
            EvaluationMetrics.accuracy(tp, fp, tn, fn),
            EvaluationMetrics.false_acceptance_rate(tp, fp, tn, fn),
            EvaluationMetrics.false_rejection_rate(tp, fp, tn, fn),
        )

    def metrics(self, pairs, thresh):
        """Confusion-matrix counts; matching pairs first half, mismatch second."""
        tp = fp = tn = fn = 0
        same_diff_point = int(len(pairs) / 2)
        for index, d in enumerate(pairs):
            dist = self.distance_func(d[0], d[1])
            if index < same_diff_point:
                tp += dist < thresh
                fn += dist >= thresh
            else:
                tn += dist > thresh
                fp += dist <= thresh
        return tp, fp, tn, fn

    # ------------------------------------------------------------------
    # 10-fold mode
    # ------------------------------------------------------------------

    def evaluate_10fold(self, labels_10fold):
        """Run LFW 10-fold cross-validation and average the three thresholds."""
        if self.X_10fold is None:
            raise ValueError("10-fold data not provided")
        if not self.fold_sizes:
            raise ValueError("fold_sizes not provided")

        folds, fold_labels = self._split_folds(labels_10fold)
        num_folds = len(folds)
        print(f"Evaluating {num_folds} folds...")

        per_fold = {key: [] for key in (
            'threshold_far001_from_below', 'accuracy_far001_from_below',
            'far_far001_from_below',       'frr_far001_from_below',
            'threshold_far001_from_above', 'accuracy_far001_from_above',
            'far_far001_from_above',       'frr_far001_from_above',
            'threshold_best_acc',          'accuracy_best_acc',
            'far_best_acc',                'frr_best_acc',
        )}

        for fold_idx, (fold_data, fold_label) in enumerate(zip(folds, fold_labels)):
            print(f"  Processing fold {fold_idx + 1}/{num_folds}...")

            mid = self._calculate_middle_threshold(fold_data, fold_label)
            results = self._calculate_fold_metrics(fold_data, fold_label, mid)

            fb_thresh, fb_acc, fb_far, fb_frr = self._find_far001_from_below(results)
            fa_thresh, fa_acc, fa_far, fa_frr = self._find_far001_from_above(results)
            ba_thresh, ba_acc, ba_far, ba_frr = self._find_best_accuracy_threshold(results)

            per_fold['threshold_far001_from_below'].append(fb_thresh)
            per_fold['accuracy_far001_from_below'].append(fb_acc)
            per_fold['far_far001_from_below'].append(fb_far)
            per_fold['frr_far001_from_below'].append(fb_frr)
            per_fold['threshold_far001_from_above'].append(fa_thresh)
            per_fold['accuracy_far001_from_above'].append(fa_acc)
            per_fold['far_far001_from_above'].append(fa_far)
            per_fold['frr_far001_from_above'].append(fa_frr)
            per_fold['threshold_best_acc'].append(ba_thresh)
            per_fold['accuracy_best_acc'].append(ba_acc)
            per_fold['far_best_acc'].append(ba_far)
            per_fold['frr_best_acc'].append(ba_frr)

            self.fold_results.append({
                'fold': fold_idx,
                'threshold_far001_from_below': fb_thresh, 'accuracy_far001_from_below': fb_acc,
                'far_far001_from_below': fb_far, 'frr_far001_from_below': fb_frr,
                'threshold_far001_from_above': fa_thresh, 'accuracy_far001_from_above': fa_acc,
                'far_far001_from_above': fa_far, 'frr_far001_from_above': fa_frr,
                'threshold_best_acc': ba_thresh, 'accuracy_best_acc': ba_acc,
                'far_best_acc': ba_far, 'frr_best_acc': ba_frr,
            })

            self._print_fold_line('from below', fb_thresh, fb_acc, fb_far, fb_frr)
            self._print_fold_line('from above', fa_thresh, fa_acc, fa_far, fa_frr)
            self._print_fold_line('best acc',   ba_thresh, ba_acc, ba_far, ba_frr)

        self._set_averages(per_fold, 'far001_from_below')
        self._set_averages(per_fold, 'far001_from_above')
        self._set_averages(per_fold, 'best_acc')

        print(f"\n✓ 10-fold evaluation complete.")
        self._print_average_summary()

    def _split_folds(self, labels_10fold):
        folds, fold_labels = [], []
        start = 0
        for size in self.fold_sizes:
            end = start + size
            folds.append(self.X_10fold[start:end])
            fold_labels.append(labels_10fold[start:end])
            start = end
        return folds, fold_labels

    def _set_averages(self, per_fold, name):
        """Compute mean of per-fold values for one threshold type."""
        for stat in ('threshold', 'accuracy', 'far', 'frr'):
            key = f'{stat}_{name}'
            values = [v for v in per_fold[key] if v is not None]
            attr = f'avg_{key}'
            if values:
                setattr(self, attr, float(np.mean(values)))
            else:
                setattr(self, attr, None)

    def _print_fold_line(self, label, thresh, acc, far, frr):
        if thresh is None:
            print(f"    {label}: (not found in fold)")
            return
        print(f"    {label}: threshold={thresh:.4f}, acc={acc:.4f}, FAR={far:.6f}, FRR={frr:.4f}")

    def _print_average_summary(self):
        rows = [
            ('FAR@0.001 from below (τ↓)', 'far001_from_below'),
            ('FAR@0.001 from above (τ↑)', 'far001_from_above'),
            ('Best accuracy',             'best_acc'),
        ]
        for label, key in rows:
            t = getattr(self, f'avg_threshold_{key}')
            a = getattr(self, f'avg_accuracy_{key}')
            far = getattr(self, f'avg_far_{key}')
            frr = getattr(self, f'avg_frr_{key}')
            if t is None:
                print(f"  {label}: (not found in any fold)")
                continue
            print(f"  {label}: threshold={t:.4f}, accuracy={a:.4f}, FAR={far:.6f}, FRR={frr:.4f}")

    def _calculate_middle_threshold(self, data, labels):
        """Midpoint between mean same-pair and mean diff-pair distance."""
        pairs = data.reshape(-1, 2, data.shape[-1])
        sames, diffs = [], []
        for pair, label in zip(pairs, labels):
            d = self.distance_func(pair[0], pair[1])
            (sames if label == 1 else diffs).append(d)
        same_avg = sum(sames) / len(sames) if sames else 0
        diff_avg = sum(diffs) / len(diffs) if diffs else 0
        return (same_avg + diff_avg) / 2

    def _calculate_fold_metrics(self, data, labels, middle_threshold):
        """Sweep thresholds for one fold."""
        pairs = data.reshape(-1, 2, data.shape[-1])
        results = {'thresholds': [], 'accuracies': [], 'fars': [], 'frrs': []}
        for t in np.linspace(start=middle_threshold * 0.7,
                             stop=middle_threshold * 1.3, num=10_000):
            acc, far, frr = self._calc_metrics_with_labels(pairs, labels, t)
            results['thresholds'].append(t)
            results['accuracies'].append(acc)
            results['fars'].append(far)
            results['frrs'].append(frr)
        return results

    # ------------------------------------------------------------------
    # Threshold-picking primitives
    # ------------------------------------------------------------------

    def _find_far001_from_below(self, results):
        """Closest threshold with FAR ≤ 0.001 (best-accuracy tie-break)."""
        fars = np.array(results['fars'])
        candidates = np.where(fars <= 0.001)[0]
        if len(candidates) == 0:
            return (None, None, None, None)
        return self._closest_to_001_then_best_acc(results, candidates, fars)

    def _find_far001_from_above(self, results):
        """Closest threshold with FAR ≥ 0.001 (best-accuracy tie-break)."""
        fars = np.array(results['fars'])
        candidates = np.where(fars >= 0.001)[0]
        if len(candidates) == 0:
            return (None, None, None, None)
        return self._closest_to_001_then_best_acc(results, candidates, fars)

    def _find_best_accuracy_threshold(self, results):
        """Threshold with the highest accuracy across the swept range."""
        idx = int(np.argmax(np.array(results['accuracies'])))
        return (results['thresholds'][idx], results['accuracies'][idx],
                results['fars'][idx], results['frrs'][idx])

    def _closest_to_001_then_best_acc(self, results, candidates, fars):
        """Among `candidates`, pick the FAR closest to 0.001; ties broken by accuracy."""
        dist = np.abs(fars[candidates] - 0.001)
        min_dist = np.where(dist == dist.min())[0]
        accs = np.array(results['accuracies'])[candidates[min_dist]]
        local = int(np.argmax(accs))
        idx = int(candidates[min_dist[local]])
        return (results['thresholds'][idx], results['accuracies'][idx],
                results['fars'][idx], results['frrs'][idx])

    def _calc_metrics_with_labels(self, pairs, labels, thresh):
        """Accuracy / FAR / FRR using explicit per-pair labels."""
        tp = fp = tn = fn = 0
        for pair, label in zip(pairs, labels):
            d = self.distance_func(pair[0], pair[1])
            if label == 1:
                tp += d < thresh
                fn += d >= thresh
            else:
                tn += d > thresh
                fp += d <= thresh
        return (
            EvaluationMetrics.accuracy(tp, fp, tn, fn),
            EvaluationMetrics.false_acceptance_rate(tp, fp, tn, fn),
            EvaluationMetrics.false_rejection_rate(tp, fp, tn, fn),
        )
