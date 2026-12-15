"""The sole authoritative IMPACTSeg label convention.

This module is intentionally data-only: all validation, model configuration,
and documentation derive class counts and names from these mappings.  It adopts
the CT formalism introduced by ``task_2maps_labels_new.json`` and makes the
historically omitted ``mask_559`` brain label explicit.
"""

from __future__ import annotations

from collections.abc import Iterable


CONVENTION_ID = "impactseg_ct_formalism_v3"
FINE_LABELS: dict[int, str] = {
    0: "background", 1: "spleen", 2: "kidney_right", 3: "kidney_left", 4: "gallbladder",
    5: "liver", 6: "stomach", 7: "aorta", 8: "inferior_vena_cava", 9: "portal_and_splenic_veins",
    10: "pancreas", 11: "adrenal_gland_right", 12: "adrenal_gland_left", 13: "left_lung_upper_lobe",
    14: "left_lung_lower_lobe", 15: "right_lung_upper_lobe", 16: "right_lung_middle_lobe",
    17: "right_lung_lower_lobe", 18: "vertebrae_l5", 19: "vertebrae_l4", 20: "vertebrae_l3",
    21: "vertebrae_l2", 22: "vertebrae_l1", 23: "vertebrae_t12", 24: "vertebrae_t11",
    25: "vertebrae_t10", 26: "vertebrae_t9", 27: "vertebrae_t8", 28: "vertebrae_t7",
    29: "vertebrae_t6", 30: "vertebrae_t5", 31: "vertebrae_t4", 32: "vertebrae_t3",
    33: "vertebrae_t2", 34: "vertebrae_t1", 35: "vertebrae_c7", 36: "vertebrae_c6",
    37: "vertebrae_c5", 38: "vertebrae_c4", 39: "vertebrae_c3", 40: "vertebrae_c2",
    41: "vertebrae_c1", 42: "esophagus", 43: "trachea", 44: "myocardium",
    45: "heart_atrium_left", 46: "heart_ventricle_left", 47: "heart_atrium_right",
    48: "heart_ventricle_right", 49: "pulmonary_artery", 50: "common_iliac_artery_left",
    51: "common_iliac_artery_right", 52: "common_iliac_vein_left", 53: "common_iliac_vein_right",
    54: "small_intestine", 55: "duodenum", 56: "colon", 57: "urinary_bladder",
    58: "humerus_left", 59: "humerus_right", 60: "scapula_left", 61: "scapula_right",
    62: "clavicle_left", 63: "clavicle_right", 64: "femur_left", 65: "femur_right",
    66: "hip_left", 67: "hip_right", 68: "sacrum", 69: "gluteus_maximus_left",
    70: "gluteus_maximus_right", 71: "gluteus_medius_left", 72: "gluteus_medius_right",
    73: "gluteus_minimus_left", 74: "gluteus_minimus_right", 75: "deep_back_muscle_left",
    76: "deep_back_muscle_right", 77: "iliopsoas_left", 78: "iliopsoas_right",
    79: "rib_1_left", 80: "rib_2_left", 81: "rib_3_left", 82: "rib_4_left", 83: "rib_5_left",
    84: "rib_6_left", 85: "rib_7_left", 86: "rib_8_left", 87: "rib_9_left", 88: "rib_10_left",
    89: "rib_11_left", 90: "rib_12_left", 91: "rib_1_right", 92: "rib_2_right",
    93: "rib_3_right", 94: "rib_4_right", 95: "rib_5_right", 96: "rib_6_right",
    97: "rib_7_right", 98: "rib_8_right", 99: "rib_9_right", 100: "rib_10_right",
    101: "rib_11_right", 102: "rib_12_right", 103: "spinal_canal", 104: "prostate",
    105: "seminal_vesicle", 106: "sternum", 107: "rectus_abdominis_right",
    108: "rectus_abdominis_left", 109: "carotid_artery_left", 110: "carotid_artery_right",
    111: "mandible", 112: "brainstem", 113: "buccal_mucosa", 114: "oral_cavity",
    115: "cochlea_left", 116: "cochlea_right", 117: "eyeball_anterior_segment_left",
    118: "eyeball_anterior_segment_right", 119: "eyeball_posterior_segment_left",
    120: "eyeball_posterior_segment_right", 121: "submandibular_gland_left",
    122: "submandibular_gland_right", 123: "thyroid", 124: "glottis", 125: "supraglottis",
    126: "lips", 127: "optic_chiasm", 128: "optic_nerve_left", 129: "optic_nerve_right",
    130: "parotid_gland_left", 131: "parotid_gland_right", 132: "lung_tumor",
}

MAP_559_LABELS: dict[int, str] = {
    0: "background", 1: "subcutaneous_tissue", 2: "muscle", 3: "abdominal_cavity",
    4: "thoracic_cavity", 5: "bones", 6: "gland_structure", 7: "pericardium",
    8: "prosthetic_breast_implant", 9: "mediastinum", 10: "spinal_cord", 11: "brain",
}


def foreground_count(label_map: dict[int, str]) -> int:
    """Return the number of foreground classes, validating contiguous IDs."""
    expected = set(range(max(label_map) + 1))
    if set(label_map) != expected or label_map.get(0) != "background":
        raise ValueError("IMPACTSeg label maps must be contiguous and include background=0.")
    return max(label_map)


def invalid_labels(values: Iterable[int], label_map: dict[int, str]) -> set[int]:
    """Return IDs that are outside the map; used by data-validation scripts."""
    valid = set(label_map)
    return {int(value) for value in values if int(value) not in valid}


FINE_FOREGROUND_COUNT = foreground_count(FINE_LABELS)
FINE_NETWORK_OUTPUTS = FINE_FOREGROUND_COUNT + 1
MAP_559_FOREGROUND_COUNT = foreground_count(MAP_559_LABELS)
MAP_559_NETWORK_OUTPUTS = MAP_559_FOREGROUND_COUNT + 1

# Structures of mask_fine that the released fine networks never output: a few tens of voxels at the training
# resolution, they were not learned (softmax ~0.001 inside the reference). The inference outputs suppress them and the
# evaluation excludes them, so the models provide FINE_FOREGROUND_COUNT - 5 = 126 structures (IDs unchanged).
NOT_PREDICTED_FINE_LABELS = ("cochlea_left", "cochlea_right", "optic_chiasm", "optic_nerve_left", "optic_nerve_right")
NOT_PREDICTED_FINE_IDS = tuple(i for i, name in FINE_LABELS.items() if name in NOT_PREDICTED_FINE_LABELS)
