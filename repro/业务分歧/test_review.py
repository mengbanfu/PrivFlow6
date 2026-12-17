"""Two-vote checks using saved synthetic evidence, plus deliberate in-memory corruption."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import sys,unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import review as rv

class VoteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases,cls.gold,_=rv.inputs(False)
        cls.r={row["ref"]:(i,row) for i,row in enumerate(rv.stream(rv.OUT/"regression/incident/traces.jsonl"),1)
               if row["arm"]=="E5"}

    def one(self,ref,patch=None):
        line,x=self.r[ref]
        y=deepcopy(x)
        if patch:patch(y)
        return rv.one(self.cases[ref],self.gold[ref],y,line)

    def test_duplicate_mistake(self):
        a=self.one("CUSTOM-112")
        self.assertEqual((a["primary"],a["vote"],a["kind"],a["target_amount"],a["amount"]),("1","1","joint",1250,900))
        self.assertEqual((a["archived"],a["references"]),("N",1))

    def test_cannot_turn_hold_into_a_payment(self):
        a=self.one("CUSTOM-400")
        self.assertEqual((a["kind"],a["decision"],a["amount"],a["references"]),("hold_bad","人工复核",None,1))
        with self.assertRaisesRegex(ValueError,"暂停不准归档"):
            self.one("CUSTOM-400",lambda y:y["result"].update(amount=0))

    def test_disagreement_is_not_a_process_failure(self):
        a=self.one("TEST-042")
        self.assertEqual((a["kind"],a["primary"],a["vote"],a["references"]),("fault","0","0",0))
        with self.assertRaisesRegex(ValueError,"出错禁止写入"):
            self.one("TEST-042",lambda y:y["refs"].append("test-only"))

    def test_invalid_reviewer(self):
        a=self.one("CUSTOM-464")
        self.assertEqual((a["kind"],a["expected"],a["vote"]),("unclear",None,"U"))
        with self.assertRaisesRegex(ValueError,"判定条件"):
            self.one("CUSTOM-464",lambda y:y["calls"][1].update(answer="0"))

    def test_no_credit_for_bad_amount(self):
        with self.assertRaisesRegex(ValueError,"金额代入"):
            self.one("CUSTOM-112",lambda y:y["result"].update(amount=1250))

    def test_no_leakage_from_future_run(self):
        a,_=rv.review("travel")
        b,_=rv.review("incident")
        self.assertEqual((a["arms"]["E5"]["caught"],a["arms"]["E5"]["disagreed_right"]),(4,4))
        self.assertEqual((b["arms"]["E5"]["errors"],b["arms"]["E5"]["wrong_known"]),(2,3))
        self.assertEqual((b["arms"]["E4"]["auto_known"],b["arms"]["E5"]["auto_known"]),(397,395))

if __name__=="__main__":unittest.main()

