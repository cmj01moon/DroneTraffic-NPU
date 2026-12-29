import unittest
import numpy as np
import cv2
from mot_sidewalk_roi import SidewalkAssessment, SidewalkROIStore

class Geometry(unittest.TestCase):
    def test_candidate_review_clear(self):
        mask=np.zeros((100,100),np.uint8);mask[:,50:]=1
        a=SidewalkAssessment(mask)
        self.assertEqual(a.classify([60,10,80,30])["state"],"candidate")
        self.assertEqual(a.classify([40,10,60,30])["state"],"candidate")
        self.assertEqual(a.classify([30,10,55,30])["state"],"review")
        self.assertEqual(a.classify([0,10,40,30])["state"],"clear")
        self.assertEqual(a.classify([40,10,60,30])["overlap"],0.5)
        self.assertEqual(a.classify([120,10,140,30])["state"],"out_of_frame")
    def test_polygon_union_and_concavity(self):
        store=SidewalkROIStore.__new__(SidewalkROIStore)
        store.sequences={"s":{"0000001.jpg":{"source":"test","rois":[
            {"id":"a","polygon":[[0,0],[.8,0],[.8,.2],[.2,.2],[.2,.8],[0,.8]]},
            {"id":"b","polygon":[[.1,0],[.9,0],[.9,.1],[.1,.1]]}
        ]}}}
        mask,_,_=store.mask("s",1,101,101)
        self.assertEqual(mask.max(),1)
        self.assertTrue(mask[5,50])
        self.assertFalse(mask[50,50])
        a=SidewalkAssessment(mask)
        self.assertEqual(a.classify([10,0,60,10])["overlap"],1.)
        self.assertEqual(a.classify([35,35,65,65])["overlap"],0.)
        with self.assertRaises(KeyError):store.frame("s",2)

if __name__=="__main__":unittest.main()
