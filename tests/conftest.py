
import pytest
import pymupdf


@pytest.fixture
def synthetic_scanned_pdf(tmp_path):
    """Create a deterministic three-page PDF containing image-only pages."""
    image_source = pymupdf.open()
    source_page = image_source.new_page(width=595, height=842)

    # Draw deterministic shapes, then rasterize them into an image.
    source_page.draw_rect(
        pymupdf.Rect(60, 60, 535, 782),
        color=(0, 0, 0),
        width=2,
    )
    source_page.draw_rect(
        pymupdf.Rect(100, 130, 495, 250),
        color=(0, 0, 0),
        fill=(0.85, 0.85, 0.85),
    )
    source_page.draw_rect(
        pymupdf.Rect(100, 290, 495, 310),
        color=(0, 0, 0),
        fill=(0.65, 0.65, 0.65),
    )

    image_bytes = source_page.get_pixmap(alpha=False).tobytes("png")
    image_source.close()

    pdf_path = tmp_path / "synthetic_image_only_fixture.pdf"
    
    document = pymupdf.open()
    for _ in range(3):
        page = document.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=image_bytes)

    document.save(pdf_path)
    document.close()

    return pdf_path
