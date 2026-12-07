import unittest
import numpy as np
import pandas as pd
from isoharmonix.evaluation import waypoints, assign, benchmark, METHODS
from isoharmonix.planner import Mood, SongRetriever, build_session, replan_second_playlist

class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cat=pd.DataFrame({'song_id':np.arange(100),'valence':np.repeat(np.linspace(2,8,10),10),'arousal':np.tile(np.linspace(2,8,10),10)})
        self.coords=self.cat[['valence','arousal']].to_numpy();self.ids=self.cat.song_id.to_numpy()
    def test_linear_endpoints_and_minimax(self):
        for n in (3,5,7):
            p=waypoints((3,8),(7,3),n,'linear');self.assertTrue(np.allclose(p[0],[3,8]));self.assertTrue(np.allclose(p[-1],[7,3]))
            self.assertAlmostEqual(np.linalg.norm(np.diff(p,axis=0),axis=1).max(),np.hypot(4,5)/(n-1))
            for shape in ('early','late'):
                q=waypoints((3,8),(7,3),n,shape);self.assertGreater(np.linalg.norm(np.diff(q,axis=0),axis=1).max(),np.linalg.norm(np.diff(p,axis=0),axis=1).max())
    def test_five_methods_unique_and_balanced_optimal(self):
        p=np.vstack([waypoints((3,8),(7,3),5,'linear'),np.tile([7,3],(5,1))]);res={}
        for m in METHODS:
            ix,d=assign(self.coords,self.ids,p,5,m,np.random.default_rng(5));self.assertEqual(len(set(ix)),10);res[m]=d.sum()
        self.assertAlmostEqual(res['balanced_joint'],res['minimum_cost'],places=9)
        self.assertLessEqual(res['minimum_cost'],res['iso_first']+1e-9)
        self.assertLessEqual(res['minimum_cost'],res['direct_first']+1e-9)
    def test_replan_b_starts_from_fresh_mood_and_excludes_a(self):
        r=SongRetriever(self.cat,check_audio=False);session=build_session(r,Mood(3,8),Mood(7,3))
        first=session[session.condition=='direct'].copy();b=replan_second_playlist(r,first,'iso',Mood(5,6),Mood(7,3));self.assertEqual(len(b),5)
        self.assertTrue(set(first.song_id).isdisjoint(b.song_id));self.assertEqual(tuple(b.iloc[0][['target_valence','target_arousal']]),(5,6));self.assertEqual(tuple(b.iloc[-1][['target_valence','target_arousal']]),(7,3))
        self.assertEqual(first.condition.unique().tolist(),['direct'])
    def test_direct_b_excludes_a(self):
        r=SongRetriever(self.cat,check_audio=False);first=build_session(r,Mood(3,8),Mood(7,3)).query("condition=='iso'");b=replan_second_playlist(r,first,'direct',Mood(5,6),Mood(7,3));self.assertTrue(set(first.song_id).isdisjoint(b.song_id));self.assertTrue((b.target_valence==7).all());self.assertTrue((b.target_arousal==3).all())
    def test_factorial_reproducible(self):
        a=benchmark(self.cat,2,seed=42);b=benchmark(self.cat,2,seed=42);self.assertEqual(len(a[0]),90);pd.testing.assert_frame_equal(a[0],b[0]);self.assertEqual(len(a[1]),45)
if __name__=='__main__': unittest.main()
