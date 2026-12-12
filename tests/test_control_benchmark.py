"""Verify that the new comparison runner preserves deployed controller behavior."""
import unittest
import numpy as np
import torch
from lunarlander.paths import ROOT
from lunarlander.study_full_pipeline import read,runtime, replay as old_online
from lunarlander.study_full_recheck import replay as old_finish
from lunarlander.landing_finish import FinishConfig
from lunarlander.study_control_benchmark import replay,control_specs,initial_fingerprint,ridge_coefficients


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study=ROOT/'artifacts/full_pipeline_v1'
        cls.base=read(cls.study/'protocol.json')
        cls.finish=dict(speed=.05,omega=.06,angle=.26,dwell=5,margin=.02)

    def compare(self,arm,old,config):
        env,policy,cal=runtime(self.study,'full',201,(20,2))
        try:
            a=replay(env,policy,cal,{},self.base['compensation'],control_specs().get(arm,dict(method='none')),
                     self.finish,899900)
            b=old(env,policy,cal,self.base['compensation'],config,899900)
            for key in ('success','timeout','steps','fuel','first_step'):
                self.assertEqual(a[key],b[key],key)
        finally:env.close()

    def test_original_online_controllers_are_unchanged(self):
        for current,old in [('D0','none'),('ema_dual','dual'),('ema_force','force_only')]:
            with self.subTest(arm=current):self.compare(current,old_online,old)

    def test_original_pre_post_contact_controllers_are_unchanged(self):
        for arm,look,settle in [('force_predict',.08,False),('force_settle',0,True),('force_combined',.08,True)]:
            with self.subTest(arm=arm):self.compare(arm,old_finish,FinishConfig(lookahead=look,settle=settle,**self.finish))

    def test_known_active_gate_recovery_is_unchanged(self):
        env,policy,cal=runtime(self.study,'full',201,(5,2))
        try:
            a=replay(env,policy,cal,{},self.base['compensation'],control_specs()['force_settle'],self.finish,740017)
            b=old_finish(env,policy,cal,self.base['compensation'],FinishConfig(settle=True,**self.finish),740017)
            self.assertEqual(a['success'],1);self.assertGreater(a['settle_steps'],0)
            for key in ('success','timeout','steps','fuel','first_step','settle_steps','gate_entries','gate_releases'):
                self.assertEqual(a[key],b[key],key)
            plain=replay(env,policy,cal,{},self.base['compensation'],control_specs()['ema_force'],self.finish,740017)
            self.assertEqual(plain['timeout'],1);self.assertEqual(a['first_step'],plain['first_step'])
        finally:env.close()

    def test_initial_conditions_do_not_depend_on_model(self):
        hashes=[]
        for seed in self.base['training_seeds']:
            env,_,_=runtime(self.study,'full',seed,(20,2))
            try:
                obs,_=env.reset(seed=899901);hashes.append(initial_fingerprint(env,obs))
            finally:env.close()
        self.assertEqual(len(set(hashes)),1)


class RidgeNumericsTests(unittest.TestCase):
    def test_large_collinear_basis_matches_augmented_least_squares(self):
        x=np.linspace(-1,1,6)
        a=np.column_stack([1e5*x,1e5*x,np.ones(6),2e5*x])[None]
        y=np.column_stack([x,x*x])[None]
        tensor=torch.tensor(a,dtype=torch.float32,requires_grad=True)
        actual=ridge_coefficients(tensor,torch.tensor(y,dtype=torch.float32))
        expected=np.linalg.lstsq(np.vstack([tensor.detach().numpy()[0].astype(float),np.sqrt(.02)*np.eye(4)]),
                                np.vstack([y[0],np.zeros((4,2))]),rcond=None)[0]
        np.testing.assert_allclose(actual.detach().numpy()[0],expected,atol=1e-7,rtol=1e-5)
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(tensor.grad).all())


if __name__=='__main__':unittest.main()
