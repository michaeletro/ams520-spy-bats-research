from pathlib import Path
import sys,tempfile,shutil,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ams520_final import load_final_tables,validate_final,holdout_contrasts
from ams520_submission_extensions import validate_extensions
class FinalPaperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tables,_=load_final_tables(ROOT/'submission_data/final_20261207')
    def test_all_current_claims(self):self.assertTrue(all(validate_final(self.tables).values()))
    def test_forward_and_dynamic_results(self):
        checks = validate_extensions(self.tables)
        self.assertTrue(all(checks.values()), checks)

    def test_activated_tail_not_hidden(self):
        t=holdout_contrasts(self.tables);self.assertAlmostEqual(t.loc['triggered','paired_delta_cvar95_bp'],4.66874001492871);self.assertEqual(t.loc['all','arrival_dates'],1)
    def test_checksum_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'data';shutil.copytree(ROOT/'submission_data/final_20261207',target);f=target/'holdout.csv';f.write_bytes(f.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'checksum'):load_final_tables(target)
    def test_invalid_denominator_rejected(self):
        t={k:v.copy() for k,v in self.tables.items()};t['holdout'].loc[t['holdout']['sample'].eq('all'),'starts']=0
        with self.assertRaisesRegex(ValueError,'support'):holdout_contrasts(t)
if __name__=='__main__':unittest.main()
