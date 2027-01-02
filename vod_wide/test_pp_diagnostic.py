import unittest
from unittest.mock import Mock
import numpy as np
from .pp_diagnostic import Control, matched
from vod_a.release import append


class Controls(unittest.TestCase):
    def test_controls(self):
        clean = np.array([[1,2,3,.6],[2,2,2,.8]],dtype="f4")
        fog = np.array([[1.0001,2,3,.1],[3,3,3,.9]],dtype="f4")
        src = Mock()
        src.scan.side_effect = [clean,fog]
        view = Control(src)
        view.zero = True
        zero = view.scan("x","clear")
        np.testing.assert_array_equal(zero[:,:3],clean[:,:3])
        self.assertTrue(clean[:,3].all() and not zero[:,3].any())
        view.zero = False
        view.keep = {"x":matched(clean,fog)}
        extra = np.array([[9,9,9]],dtype="f4")
        cloud = append(view.scan("x","0.200"),extra)
        np.testing.assert_array_equal(cloud[0],fog[0])
        np.testing.assert_array_equal(cloud[1:],[[9,9,9,0]])
