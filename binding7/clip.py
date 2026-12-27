"""RoboTwin camera.py:82. Specified for both wrist cameras and the head."""
CLIP=(.1,100.)
def visible(z,uncertainty):
    return (z>CLIP[0]+uncertainty) & (z<CLIP[1]-uncertainty)
