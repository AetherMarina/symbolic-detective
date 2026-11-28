CLASS_DISPLAY_NAMES = {
    "eight_pointed_star": "Eight-Pointed Star",
    "six_pointed_star": "Six-Pointed Star",
    "five_pointed_star": "Five-Pointed Star",
    "eight_petal_rosette": "Eight-Petal Rosette",
    "rosette_other": "Rosette (Other)",
    "negative_control": "Other",
    "unknown": "Unknown Motif",
}


def format_class_name(class_id: str) -> str:
    return CLASS_DISPLAY_NAMES.get(
        class_id, class_id.replace("_", " ").title()
    )
