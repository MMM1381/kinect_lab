"""Create the A4 lens-calibration target (requires optional reportlab)."""

import argparse
from pathlib import Path


def create_target(output):
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfgen.canvas import Canvas

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = landscape(A4)
    canvas = Canvas(str(output), pagesize=(width, height), invariant=True)
    canvas.setTitle('Kinect lens calibration - 25 mm checkerboard')
    canvas.setAuthor('Kinect Lab')
    square = 25 * mm
    left = (width - 10 * square) / 2
    bottom = (height - 7 * square) / 2
    canvas.setFillColorRGB(0, 0, 0)
    for row in range(7):
        for column in range(10):
            if (row + column) % 2 == 0:
                canvas.rect(left + column * square, bottom + row * square,
                            square, square, stroke=0, fill=1)
    canvas.setFont('Helvetica', 8)
    canvas.drawCentredString(width / 2, height - 9 * mm,
                            'LENS CALIBRATION  |  9 x 6 inner corners  |  25.00 mm squares')
    canvas.setFont('Helvetica', 7)
    canvas.drawCentredString(width / 2, 14 * mm,
                            'A4 landscape. Print at Actual size / 100%. Disable Fit to page.')
    canvas.setLineWidth(.2 * mm)
    for x in ((width - 100 * mm) / 2, (width + 100 * mm) / 2):
        canvas.line(x, 9 * mm, x, 12 * mm)
    canvas.line((width - 100 * mm) / 2, 10.5 * mm, (width + 100 * mm) / 2, 10.5 * mm)
    canvas.setFont('Helvetica', 6)
    canvas.drawCentredString(width / 2, 5.5 * mm,
                            'Verify this line is 100 mm; full checkerboard width is 250 mm.')
    canvas.showPage()
    canvas.save()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('output/pdf/kinect_intrinsic_checkerboard_25mm.pdf'))
    print(create_target(parser.parse_args().output).resolve())
