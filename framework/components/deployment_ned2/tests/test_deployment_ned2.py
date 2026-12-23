"""Tests for T25 Parked Physical Niryo Ned2 Deployment Readiness (code & docs)."""
import os
import py_compile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


class TestDeploymentNed2Readiness(unittest.TestCase):
    def test_deployment_script_syntax_and_assets_exist(self):
        deploy_py = os.path.join(ROOT, "deployment_code", "ned2_tracking_deploy.py")
        self.assertTrue(os.path.isfile(deploy_py))
        py_compile.compile(deploy_py, doraise=True)
        urdf = os.path.join(ROOT, "deployment_code", "test_assets", "ned2.urdf")
        self.assertTrue(os.path.isfile(urdf))


if __name__ == "__main__":
    unittest.main()
