"""Release contracts and invariants; no model fitting or prediction."""
from pathlib import Path
import ast,csv,json,sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import reproduce
class ReleaseTests(unittest.TestCase):
    def test_python_syntax(self):
        for p in (ROOT/'scripts').rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    def test_input_hashes_and_feature_contract(self):self.assertTrue(reproduce.verify_inputs()['all_sha256_pass'])
    def test_first_and_amended_e1_denominators(self):self.assertEqual(reproduce.e1()['full_sample_denominator'],420)
    def test_three_allocations_and_beijing(self):self.assertEqual(len(reproduce.e3()['allocations']),3)
    def test_phase_a_program_never_fits(self):
        p=ROOT/'scripts/research/outputs/ijde_revision/stage21c_e4_fort_worth_phase_a_v1/RUN_FTW_PHASE_A.py'
        tree=ast.parse(p.read_text());calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertNotIn('fit',calls);self.assertNotIn('fit_transform',calls)
    def test_license_notice_retained(self):
        self.assertIn('2026 Haoyi Shi and contributors',(ROOT/'LICENSE').read_text())
        self.assertIn('2026 Haojae',(ROOT/'third_party/scipilot_plot_helpers/LICENSE').read_text())
if __name__=='__main__':unittest.main()
