"""Exhaustive support-set checks and tests for the stronger synthetic observer."""
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
import itertools
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import conditional_seal as m

class SealTests(unittest.TestCase):
    def test_domain(self):
        n=0
        for route,c,s,k in itertools.product(m.ROUTES,m.ALL,"XY",("valid","zone")):
            prior,=[p for p in m.CANDIDATES if c in p]
            value=m.expose(k,route,c,s)
            direct="".join(a for a in prior if (a in m.ROUTES[route])==(c in m.ROUTES[route]))
            self.assertEqual(m.candidates(prior,k,route,value,s),direct)
            self.assertEqual(m.candidates(prior,k,route,value),direct if k=="zone" else prior)
            n+=1
        self.assertEqual(n,96)

    def test_both_seals_required(self):
        self.assertEqual(m.candidates("EFGH","valid","铁路",True),"EFGH")
        self.assertEqual(m.candidates("EFGH","valid","铁路",True,"Y"),"H")
        self.assertEqual(m.candidates("EFGH","valid","铁路",False,"Y"),"EFG")
        self.assertEqual(m.candidates("EFGH","zone","铁路","X"),"EFG")

    def test_support_is_not_probability(self):
        for i in range(50,101):
            v=m.soft("EFGH","铁路",True,"Y",Q(i,100))
            self.assertEqual(v["H"],Q(i,i+3*(100-i)))
            self.assertEqual(sum(v.values()),1)
            self.assertEqual(len(v),4 if i<100 else 1)

    def test_no_bootstrap_of_unseen_worlds(self):
        a=m.compute()
        self.assertEqual(len(a["records"]),144)
        for b in a["arms"].values():
            self.assertEqual((b["n"],b["groups_total"],b["groups"],b["held"]),(48,24,2,1))
            self.assertEqual(b["extra_ids"],["CUSTOM-6012","CUSTOM-6013","CUSTOM-6018","CUSTOM-6019"])
            self.assertEqual(b["original_candidates"],{2:16,4:32})
            self.assertEqual(b["extra_candidates"],{1:4,2:16,3:12,4:16})

    def test_reject_a_falsely_delivered_seal(self):
        first=next(m.rows(m.TRIP/"traces.jsonl"))
        case=next(x for x in m.rows(m.P2/"travel_inputs.jsonl") if x["claim"]["ref"]==first["ref"])
        invalid=deepcopy(first)
        invalid["events"][3]["fields"].append("seal")
        with self.assertRaisesRegex(ValueError,"交付约束"):m.reveal(invalid,case,1)

if __name__=="__main__":unittest.main()

