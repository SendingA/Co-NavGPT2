import unittest
import numpy as np
from src.perception.open_vocabulary import compose_labels,pixel_counts,summarize_pixels,match_instances


class OpenVocabularyMetricTests(unittest.TestCase):
    def test_large_class_ids_do_not_wrap_or_collide_with_void(self):
        masks=np.array([[[1,0],[0,1]]],bool)
        labels=compose_labels(masks,[700],[.9],(2,2),820)
        self.assertEqual(labels.dtype,np.uint16)
        self.assertEqual(labels[0,0],701)
        gt=np.array([[701,65535],[0,701]],np.uint16)
        counts=pixel_counts(gt,labels,820)
        self.assertEqual(counts[1].sum(),3)
        self.assertEqual(summarize_pixels(counts,820)['miou'],1.)

    def test_unmatched_promptfree_label_is_not_background_or_correct(self):
        gt=np.array([[1,65535]],np.uint16)
        pred=np.array([[821,0]],np.uint16)
        counts=pixel_counts(gt,pred,820)
        self.assertEqual(summarize_pixels(counts,820)['miou'],0.)

    def test_box_quality_independent_of_mask_and_class_agnostic_separate(self):
        gt=np.ones((4,4),np.uint16)*301
        instances=np.ones((4,4),int)*15
        boxes=np.array([[0.,0.,4.,4.],[0.,0.,4.,4.]])
        masks=np.zeros((2,4,4),bool)
        result=match_instances(gt,instances,masks,boxes,np.array([300,300]),np.array([.9,.8]),820,min_pixels=1)
        np.testing.assert_array_equal(result['box_aware'][300],[1,1,0])
        np.testing.assert_array_equal(result['mask_aware'][300],[0,0,1])
        result=match_instances(gt,instances,np.ones((1,4,4),bool),boxes[:1],np.array([500]),np.array([.9]),820,min_pixels=1)
        self.assertEqual(result['box_aware'][:,0].sum(),0)
        self.assertEqual(result['mask_agnostic'][:,0].sum(),1)


if __name__=='__main__':unittest.main()
