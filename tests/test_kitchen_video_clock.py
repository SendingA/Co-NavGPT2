import unittest

from scripts import read_kitchen_video_clock as clock


class KitchenClockTest(unittest.TestCase):
    def test_variable_speed_and_support(self):
        t=clock.transcript()
        self.assertEqual(len(t),504)
        self.assertEqual(len(set(t)),352)
        self.assertEqual(sum(x<0 for x in t),8)
        self.assertEqual(sum(x>8308 for x in t),5)
        self.assertEqual(t[149:151],[3420,3422])
        self.assertEqual(t[179:181],[3422,3423])
        self.assertEqual(t[300:303],[3430,3432,3457])
        self.assertEqual(t[497:501],[8282,8307,8332,8357])
        self.assertEqual([clock.text_label(t[i]) for i in (0,149,300,503)],
                         ["-1.77","34.2","34.3","84.32"])

    @unittest.skipUnless(clock.LOCAL.is_file(),"real NIST comparison asset not present")
    def test_pixel_verifier_detects_wrong_frame_assignment(self):
        images=clock.crops(clock.LOCAL,False)
        labels=list(map(clock.text_label,clock.transcript()))
        self.assertEqual(clock.validate(images,labels)["frames_confirmed"],504)
        labels[368]="50.82"  # plausible visually/stats-wise, but not printed on this frame
        with self.assertRaisesRegex(ValueError,r"Unconfirmed frame 368"):
            clock.validate(images,labels)


if __name__=="__main__":
    unittest.main()
