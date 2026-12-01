"""Coverage gains must not recover holes, depth switches, or occluded colors."""
import unittest
import numpy as np
from test_pipeline import frame
from kinect_pipeline.quality import assess,quality_profile


def set_depth(f, mask, depth):
    ratio=depth/f.depth_mm[mask].astype(float)
    f.xyz_m[mask] *= ratio[:,None]
    f.depth_mm[mask] = depth


class QualityProfileTests(unittest.TestCase):
    def test_narrow_surface_keeps_interior_and_rejects_both_boundaries(self):
        frames=[frame(i*33) for i in range(12)]
        mask=np.zeros((480,640),bool);mask[100:160,100:108]=True
        for f in frames:set_depth(f,mask,950)
        old,_,_=assess(frames[6],frames,quality_profile('conservative'))
        new,_,_=assess(frames[6],frames,quality_profile('balanced'))
        self.assertFalse(old[120,104]);self.assertTrue(new[120,104])
        self.assertFalse(new[120,100]);self.assertFalse(new[120,107])
        # RGB protection must not repeat the native geometry inset, even when
        # retaining the previous two-pixel native margin.
        same_native_margin,_,_=assess(frames[6],frames,quality_profile('balanced',edge_margin=2))
        self.assertTrue(same_native_margin[120,104])

    def test_consensus_keeps_stable_reference_despite_one_bad_frame(self):
        frames=[frame(i*33) for i in range(12)]
        mask=np.zeros((480,640),bool);mask[200:220,200:220]=True
        set_depth(frames[0],mask,1030)
        old,_,_=assess(frames[6],frames,quality_profile('conservative'))
        new,_,_=assess(frames[6],frames,quality_profile('balanced'))
        self.assertFalse(old[210,210]);self.assertTrue(new[210,210])
        _,_,_,stages=assess(frames[0],frames,quality_profile('balanced'),return_stages=True)
        self.assertFalse(stages['temporal_safe'][210,210])

    def test_two_bad_frames_or_bimodal_depth_do_not_pass_consensus(self):
        mask=np.zeros((480,640),bool);mask[200:220,200:220]=True
        for bad_count in (2,6):
            frames=[frame(i*33) for i in range(12)]
            for f in frames[:bad_count]:set_depth(f,mask,1030)
            accepted,_,_=assess(frames[8],frames,quality_profile('balanced'))
            self.assertFalse(accepted[210,210])

    def test_holes_and_corresponding_xyz_are_never_filled(self):
        frames=[frame(i*33) for i in range(12)]
        for f in frames:f.depth_mm[100,100]=0;f.xyz_m[100,100]=0
        saved=frames[6].xyz_m.copy()
        accepted,geometry,_=assess(frames[6],frames,quality_profile('balanced'))
        self.assertFalse(accepted[100,100]);self.assertFalse(geometry[100,100])
        np.testing.assert_array_equal(saved,frames[6].xyz_m)

    def test_unsafe_frontmost_sample_does_not_reveal_background_color(self):
        frames=[frame(i*33) for i in range(12)]
        mask=np.zeros((480,640),bool);mask[100,100]=True
        for f in frames:
            set_depth(f,mask,950)
            f.color_uv[200,200]=f.color_uv[100,100]
        accepted,_,_=assess(frames[6],frames,quality_profile('balanced'))
        self.assertFalse(accepted[100,100]);self.assertFalse(accepted[200,200])


if __name__=='__main__':unittest.main()
