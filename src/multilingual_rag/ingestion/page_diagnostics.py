def diagnose_page(
    page,
    low_text_threshold: int = 100,
) -> dict:
    """Diagnose extracted text and image content on a PDF page."""

    if low_text_threshold < 0:
        raise ValueError("low_text_threshold must be non-negative")

    text = page.get_text("text")
    character_count = len(text.strip())

    images = page.get_image_info()
    contains_images = bool(images)

    low_text = character_count < low_text_threshold

    if character_count > 0:
        classification = "TEXT"
    elif contains_images:
        classification = "IMAGE-ONLY"
    else:
        classification = "BLANK"

    ocr_candidate = (
        character_count == 0
        and contains_images
    )

    review_recommended = (
        low_text
        or classification in {"IMAGE-ONLY", "BLANK"}
    )

    return {
        "classification": classification,
        "character_count": character_count,
        "low_text": low_text,
        "contains_images": contains_images,
        "ocr_candidate": ocr_candidate,
        "review_recommended": review_recommended,
    }