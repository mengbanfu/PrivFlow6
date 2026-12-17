import { api } from "./source";
import { useEffect, useState } from "react";
import { Button, Select } from "antd";

type Budget = {
  d: number;
  gamma: number;
  above_half: number;
  informative: number;
  released: number;
  correct_bounded: number;
  max_bound: string;
};
type Result = {
  method: string;
  k: number;
  n: number;
  budgets: Budget[];
};
type Props = {
  worst: number;
  limit: number;
  setLimit: (k: number) => void;
};
export default function Risk({ worst, limit, setLimit }: Props) {
  const [extra, setExtra] = useState(0);
  const [ratio, setRatio] = useState(2);
  const [records, load] = useState<Result[]>([]);
  useEffect(() => {
    api("risk")
      .then((json) => load(json?.travel || []))
      .catch(() => load([]));
  }, []);
  const k = extra + ratio + 1;
  const final = worst < limit ? 4 : worst;
  const bound = (count: number) =>
    ratio / (ratio + Math.max(1, count - extra) - 1);
  const pct = (p: number) => (p * 100).toFixed(1).replace(/\.0$/, "") + "%";
  return (
    <div className="conditional" data-testid="risk">
      <div className="sectionHead">
        <h3>保留两个候选，就一定难猜吗？</h3>
        <span>补充实验 S4 · 只在当前试算中生效</span>
      </div>
      <p>
        已知住宿等级时有四个候选。试着把上方交通方式改成民航，再设置审批方的额外线索。每个可行回答都要检查，目标是让猜中最可能地点的概率不超过一半。
      </p>
      <div className="assumptions">
        <label>
          还可能排除几个地点 d
          <Select
            aria-label="排除数量"
            value={extra}
            onChange={setExtra}
            options={[
              { value: 0, label: "0 个 · 不再排除" },
              { value: 1, label: "至多 1 个" },
            ]}
          />
        </label>
        <label>
          最大与最小可能性的比值上限 Γ
          <Select
            aria-label="权重倍数"
            value={ratio}
            onChange={setRatio}
            options={[
              { value: 1, label: "1 倍 · 等可能" },
              { value: 2, label: "至多 2 倍" },
            ]}
          />
        </label>
        <Button size="large" disabled={k === limit} onClick={() => setLimit(k)}>
          {limit === k ? "已采用" : "试用"}建议阈值 k = {k}
        </Button>
      </div>
      <div className="riskreadout">
        <div>
          若直接给分区，最坏分支有 {worst} 个候选
          <b>{pct(bound(worst))}</b>
        </div>
        <div>
          当前试算选择{worst < limit ? "代算" : "交付分区"}，最少 {final} 个候选
          <b className={final >= k ? "ok" : "bad"}>
            {pct(bound(final))} · {final >= k ? "达标" : "超出一半"}
          </b>
        </div>
      </div>
      <p>
        上面是给定假设下的概率上界。保留 n 个候选时，令 m = max(1, n −
        d)，最坏值为 Γ / (Γ + m −
        1)。如果外部信息超出设定范围，这个上界就不适用。修改此处不会重跑申请或改写模型结论。
      </p>
      {records.length > 0 && (
        <>
          <h3>同样的假设用于 320 笔实测申请</h3>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>混合配置</th>
                  <th>上界超过一半</th>
                  <th>正确且达标</th>
                  <th>交付分区</th>
                  <th>缩小候选集</th>
                </tr>
              </thead>
              <tbody>
                {records.map((r) => {
                  const item = r.budgets.find(
                    (b) => b.d === extra && b.gamma === ratio,
                  );
                  if (!item) return null;
                  return (
                    <tr
                      key={r.method + r.k}
                      className={r.method === "PF" && r.k === k ? "focus" : ""}
                    >
                      <td>
                        {r.method === "PF" ? "联合检查 k = " + r.k : "全程代算"}
                      </td>
                      <td>{item.above_half}</td>
                      <td>{item.correct_bounded}</td>
                      <td>{item.released}</td>
                      <td>{item.informative}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p>
            每行是重新推理 320
            笔后的统计。概率上界由候选集合推导，没有观察真实猜测行为。客运分区与等级重合，交付分区可能不会缩小候选集。
          </p>
        </>
      )}
    </div>
  );
}
