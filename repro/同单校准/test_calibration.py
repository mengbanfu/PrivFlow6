"""Check arithmetic and isolation on real validation measurements, without executing any new model."""
import math, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import context_calibration as c

class TestCalibration(unittest.TestCase):
    def test_catalog(self):
        prompts,truth,s=c.make_inputs()
        self.assertEqual(s["counts_by_size"],{0:40,1:32,2:40,3:16})
        self.assertEqual(len(prompts),512)
        self.assertEqual([p["id"] for p in prompts],[p["id"] for p in truth])
        mapping={}
        for line in (c.HERE/"新场景.psv").read_text("utf8").splitlines()[1:]:
            domain,s,a,pa,x,b,pb,y=line.split("|")
            mapping[s,a,pa]=set(x.split(","))
            mapping[s,b,pb]=set(y.split(","))
        self.assertEqual(len(mapping),64)
        for q,t in zip(prompts,truth,strict=True):
            self.assertEqual(set(q),{"id","prompt"})
            body=q["prompt"][1]["content"]
            for k in ("field","sender","receiver","purpose"):
                self.assertIn(t[k],body)
            self.assertNotIn(t["id"],body)
            rule=mapping[t["sender"],t["receiver"],t["purpose"]]
            allowed=t["status"]!="授权失效" and t["field"] in rule and t["received"]!=t["field"]
            self.assertEqual(allowed,t["answer"]=="Y")
            self.assertEqual(t["received"] is not None,t["status"]=="已有证据")
    def test_score_and_counts(self):
        g=c.records(c.P2/"val.jsonl")
        t=[dict(id=r["id"],group=r["metadata"]["scenario"],cluster=r["metadata"]["domain"],
                status=r["metadata"]["status"],answer=r["chosen"][0]["content"]) for r in g]
        sets={}
        for n in c.MODELS:
            data=c.read(c.TRAIN/"logs"/("dpo" if n=="base" else n)/"reload.json")["records"]
            sets[n]=c.raw_scores([dict(id=r["id"],**r["base" if n=="base" else "current"]) for r in data])
        model=c.train_calibration()["models"]
        raw,obs=c.compute(t,model,sets)
        self.assertEqual(len(raw),2160)
        self.assertEqual(c.add([x[-1] for x in obs["dpo_raw"]]),[89,85,106,134,5,56,52,5,60])
        self.assertEqual(c.add([x[-1] for x in obs["base_raw"]]),[104,134,106,134,0,56,60,0,60])
        for key,items in obs.items():
            for i in range(0,len(items),2):
                score=c.rates(items[i][3])
                self.assertTrue(all(x is None or 0<=x<=1 for x in score.values()))
        # Accumulate gradients independently from predictions on validation observations.
        for n in c.MODELS:
            for method in ("global","within"):
                fit=model[n][method]; b=fit["coef"]
                grad=[0.]+[c.REG*v for v in b[1:]]
                for r in raw:
                    if r["method"]!=method or r["model"]!=n:continue
                    p=1/(1+math.exp(-r["score"]))
                    y=int(r["answer"]=="Y")
                    z=c.standardize(fit,[r["original_log_odds"],r["centered_score"]])
                    for j,v in enumerate(z):grad[j]+=(p-y)*v/(212 if y else 268)
                self.assertLess(max(map(abs,grad)),1.e-10)

if __name__=="__main__":unittest.main()
