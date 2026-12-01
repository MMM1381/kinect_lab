"""Create the physical 95 mm robot-registration target (requires ReportLab)."""
import argparse
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm


def make_target(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(path),pagesize=A4)
    c.setTitle('Robot frame target - 95 mm centers, 18 mm grip pad')
    c.setAuthor('Kinect Lab')
    def text(x,y,value,size=9,bold=False,center=False):
        c.setFillGray(0);c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        (c.drawCentredString if center else c.drawString)(x*mm,y*mm,value)
    text(105,279,'ROBOT FRAME TARGET',17,True,True)
    text(105,270,'100 x 150 mm panel | 95 mm center spacing | 18 mm grip pad',9,False,True)
    left,bottom,width,height=55,100,100,150
    c.setStrokeGray(.45);c.setLineWidth(.2*mm);c.setDash(3*mm,2*mm)
    c.rect(left*mm,bottom*mm,width*mm,height*mm);c.setDash()
    text(105,253,'CUT ALONG THE DASHED PANEL BORDER',7,False,True)
    x,small_y,large_y=105,230,135
    # Unconnected guide marks leave the disk's outer silhouette unobstructed.
    c.setStrokeGray(.55);c.setLineWidth(.2*mm);c.setDash(2*mm,2*mm)
    for lo,hi in [(241,246),(165,214),(102,105)]:
        c.line(x*mm,lo*mm,x*mm,hi*mm)
    c.setDash()
    c.setStrokeGray(0);c.setFillGray(0);c.setLineWidth(.3*mm)
    c.circle(x*mm,small_y*mm,9*mm,stroke=1,fill=0)
    c.line((x-3)*mm,small_y*mm,(x+3)*mm,small_y*mm)
    c.line(x*mm,(small_y-3)*mm,x*mm,(small_y+3)*mm)
    for sign in (-1,1):
        c.line((x+sign*11)*mm,small_y*mm,(x+sign*15)*mm,small_y*mm)
    text(105,215,'GRIP CENTER - 18 mm DIAMETER',6.7,True,True)
    c.circle(x*mm,large_y*mm,25*mm,stroke=0,fill=1)
    c.setStrokeGray(1);c.setLineWidth(.25*mm)
    c.line((x-2)*mm,large_y*mm,(x+2)*mm,large_y*mm)
    c.line(x*mm,(large_y-2)*mm,x*mm,(large_y+2)*mm)
    text(105,104,'TARGET DISK - 50 mm DIAMETER',6.7,True,True)
    # Plumb alignment: small open anchor above the grip ring.
    c.setStrokeGray(0);c.setLineWidth(.2*mm)
    c.circle(x*mm,247*mm,.8*mm,stroke=1,fill=0)
    text(111,246.2,'PLUMB',5.5)
    # Center-to-center dimension, kept clear of both circle silhouettes.
    dim_x=65
    c.setStrokeGray(.4);c.setLineWidth(.2*mm)
    c.line(dim_x*mm,large_y*mm,dim_x*mm,small_y*mm)
    for y in (small_y,large_y):
        c.line((dim_x-3)*mm,y*mm,(dim_x+3)*mm,y*mm)
    c.saveState();c.translate(61*mm,182.5*mm);c.rotate(90)
    c.setFont('Helvetica-Bold',8);c.setFillGray(0);c.drawCentredString(0,0,'95.0 mm CENTER TO CENTER');c.restoreState()
    # Gravity cue with a deliberate gap from the target disk.
    c.setStrokeGray(.3);c.setFillGray(.3);c.setLineWidth(.3*mm)
    c.line(145*mm,205*mm,145*mm,178*mm)
    p=c.beginPath();p.moveTo(143*mm,181*mm);p.lineTo(145*mm,178*mm);p.lineTo(147*mm,181*mm);c.drawPath(p,stroke=1)
    text(145,172,'DOWN',6,True,True);text(145,168,'ROBOT -Z',5.8,False,True)
    text(25,86,'PRINT AND MOUNT',10,True)
    instructions=[
        'Print on A4 at 100% / Actual size. Turn off Fit, Shrink and borderless enlargement.',
        'Check the 100 mm bar below and the 95 mm center spacing with a ruler.',
        'Attach the panel flat to a rigid backing. Center the 18 mm contact pad on the upper cross.',
        'For a vertical check, hang a weighted thread from PLUMB and align it with the centerline.',
        'Check side tilt too. Remove the thread before capture; printed guides alone do not prove verticality.',
        'For this board, enter circle-center distance 9.5 cm. The disk must be directly below the grip center.',
    ]
    for i,line in enumerate(instructions):text(25,79-i*6,line,8.1)
    c.setStrokeGray(0);c.setLineWidth(.3*mm);c.line(55*mm,29*mm,155*mm,29*mm)
    for i in range(11):
        xx=55+i*10;c.line(xx*mm,27*mm,xx*mm,31*mm)
        text(xx,22,str(i*10),6,False,True)
    text(105,14,'100 mm scale check - never measure from a screen preview',7,False,True)
    c.showPage();c.save()
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'config/robot_target_95mm.pdf')
    args=parser.parse_args();print(make_target(args.output))
