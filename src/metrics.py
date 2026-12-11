"""One declared evaluation protocol; preserve all cases, absent organs, and units."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from skimage.metrics import (normalized_root_mse, peak_signal_noise_ratio,
                             structural_similarity)


def slice_dice_rows(prediction, target):
    """Per-axial-slice Dice for every organ that appears on that slice.

    Recorded because the manuscript never states the pooling level: volume Dice (the declared
    protocol) and slice-mean Dice give systematically different numbers, and the historical code base
    pooled per slice. Both are reported, neither is used to choose weights.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching3D label maps')
    rows = []
    for index in range(target.shape[0]):
        gt_slice, pred_slice = target[index], prediction[index]
        for label in range(1, 9):
            gt, pred = gt_slice == label, pred_slice == label
            total = int(gt.sum()) + int(pred.sum())
            if not total:
                continue
            rows.append({'slice': index, 'class_id': label,
                         'dice': 2 * np.count_nonzero(gt & pred) / total})
    return rows


def summarize_slice_dice(rows):
    """Macro over organs of the slice-mean Dice, plus the number of scored slices per organ."""
    per_organ, slices = {}, {}
    for row in rows:
        per_organ.setdefault(row['class_id'], []).append(row['dice'])
        slices.setdefault(row['class_id'], set()).add(row['slice'])
    present = {label: values for label, values in per_organ.items() if values}
    if not present:
        return {'dice_percent': None, 'per_organ': {}, 'scored_slices': 0}
    per_organ_dice = {label: float(np.mean(values) * 100) for label, values in present.items()}
    return {'dice_percent': float(np.mean(list(per_organ_dice.values()))),
            'per_organ': {str(label): value for label, value in sorted(per_organ_dice.items())},
            'scored_slices': sum(len(values) for values in slices.values())}


def segmentation_metrics(prediction, target, spacing=(1., 1., 1.)):
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching3D label maps')
    rows = []
    for label in range(1, 9):
        pred, gt = prediction == label, target == label
        p, g = int(pred.sum()), int(gt.sum())
        dice = 2 * np.count_nonzero(pred & gt) / (p + g) if p + g else None
        hd95 = None
        if p and g:
            # Crop joint support plus a voxel margin; preserves surface distances.
            support = np.where(pred | gt)
            region = tuple(slice(max(int(s.min()) - 1, 0), min(int(s.max()) + 2, pred.shape[i])) for i, s in enumerate(support))
            pred, gt = pred[region], gt[region]
            structure = generate_binary_structure(3, 1)
            ps = pred ^ binary_erosion(pred, structure=structure, border_value=0)
            gs = gt ^ binary_erosion(gt, structure=structure, border_value=0)
            distances = np.concatenate([distance_transform_edt(~gs, sampling=spacing)[ps],
                                        distance_transform_edt(~ps, sampling=spacing)[gs]])
            hd95 = float(np.percentile(distances, 95))
        rows.append({'class_id': label, 'dice': float(dice) if dice is not None else None,
                     'hd95': hd95, 'gt_voxels': g, 'pred_voxels': p})
    return rows


def summarize_segmentation(rows, tolerance='strict'):
    if tolerance != 'strict':
        raise ValueError('Only the documented present-GT macro is implemented for training; '
                         'use hamdcf.report with an explicit tolerance for the archived variant')
    means, distances = [], []
    for label in range(1, 9):
        present = [r for r in rows if r['class_id'] == label and r['gt_voxels'] > 0]
        if not present:
            raise ValueError(f'No ground truth for class{label}; cannot report8-organ macro')
        means.append(float(np.mean([r['dice'] for r in present])))
        distances.append(None if any(r['hd95'] is None for r in present)
                         else float(np.mean([r['hd95'] for r in present])))
    return {'protocol': 'present_GT_organ_macro', 'dice_percent': float(np.mean(means) * 100),
            'hd95': None if any(d is None for d in distances) else float(np.mean(distances)),
            'per_organ_dice_percent': [v * 100 for v in means],
            'missed_present_organs': sum(r['gt_voxels'] > 0 and r['pred_voxels'] == 0 for r in rows),
            'false_positive_absent_organs': sum(r['gt_voxels'] == 0 and r['pred_voxels'] > 0 for r in rows)}


def reconstruction_metrics(prediction, target):
    pred, gt = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
    if pred.shape != gt.shape or gt.ndim != 3 or min(gt.shape) < 7:
        raise ValueError('Expected matching3D volumes, axes at least7')
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError('Non-finite predictions or reference')
    if gt.min() < 0 or gt.max() > 1:
        raise ValueError('Fixed range1 protocol expects normalized reference')
    mse = float(np.mean((pred - gt) ** 2))
    energy = float(np.mean(gt ** 2))
    return {'psnr_db': float(-10 * np.log10(mse)) if mse > 0 else None,
            'psnr_infinite': mse == 0,
            'ssim': float(structural_similarity(gt, pred, data_range=1., channel_axis=None, win_size=7)),
            'nmse': mse / energy if energy else None,
            'protocol': 'whole_volume_3D_fixed_range1_independent_half_minmax_no_clipping'}


def archived_reconstruction_metrics(prediction, target, threshold=0.05):
    """Candidate historical convention reconstructed from archived `calculate_metrics.py`.

    The original logs/weights do not establish that this script produced the paper's
    26.508 dB / 0.969 / 0.025. Its convention differs from
    `reconstruction_metrics` in three ways that are not cosmetic: voxels of the reference at or below
    0.05 are zeroed in *both* volumes, PSNR/NMSE are then computed on the non-zero reference voxels
    only, and SSIM is computed on the whole volume with `channel_axis=0` (the archive's own fallback
    from the removed `multichannel=True`). `data_range` is the min/max span of the selected voxels for
    PSNR and of the whole volume for SSIM, exactly as the archive computed them.

    This is a *scoring* convention only. It never enters training, never selects weights, and the main
    report keeps `reconstruction_metrics` as the declared protocol; both rows are reported side by side
    so a reader can tell a protocol difference from a model difference.
    """
    pred, gt = np.array(prediction, np.float32), np.array(target, np.float32)
    if pred.shape != gt.shape or gt.ndim != 3:
        raise ValueError('Expected matching 3D volumes')
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError('Non-finite predictions or reference')
    mask = gt <= threshold
    pred = pred.copy()
    gt = gt.copy()
    pred[mask] = 0
    gt[mask] = 0
    selected = gt != 0
    v_pred, v_gt = pred[selected], gt[selected]
    if v_gt.size == 0:
        return None
    psnr_range = float(max(v_gt.max(), v_pred.max()) - min(v_gt.min(), v_pred.min()))
    ssim_range = float(max(gt.max(), pred.max()) - min(gt.min(), pred.min()))
    if psnr_range <= 0 or ssim_range <= 0:
        return None
    mse = float(np.mean((v_gt - v_pred) ** 2))
    return {'psnr_db': float(peak_signal_noise_ratio(v_gt, v_pred, data_range=psnr_range)),
            'ssim': float(structural_similarity(gt, pred, data_range=ssim_range, channel_axis=0)),
            'nmse': float(normalized_root_mse(v_gt, v_pred) ** 2),
            'scored_voxels': int(v_gt.size),
            'total_voxels': int(gt.size),
            'psnr_data_range': psnr_range,
            'ssim_data_range': ssim_range,
            'mse_on_scored_voxels': mse,
            'protocol': 'archived_script_zero_below_0p05_nonzero_reference_voxels_ssim_channel_axis0'}
