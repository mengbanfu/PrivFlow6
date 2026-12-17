import { api } from "./source";
import { useEffect, useState } from "react";
import { Select, Button } from "antd";
type RecordS1 = {
  method: string;
  prior: string;
  route: string;
  classes: Record<string, string>;
  exposed: number;
  singletons: string[];
};
const methods: Record<string, string> = {
  LOCAL: "逐项放行",
  VALUE: "只检查真实答案",
  FIXED_RAIL: "铁路一律代算",
  FIXED_SAFE: "保守固定规则",
  PF_COARSE: "控制器只知等级",
  PF_KNOWN: "纳入额外线索",
  DELEGATE: "全程代算",
};
export default function Prior() {
  const [rows, set] = useState<RecordS1[]>([]);
  const [prior, scope] = useState("ABC"),
    [route, transport] = useState("民航");
  useEffect(() => {
    api("priors")
      .then(set)
      .catch(() => set([]));
  }, []);
  if (!rows.length) return null;
  const current = rows.filter((a) => a.prior === prior && a.route === route);
  const choices = Array.from(new Set(rows.map((a) => a.prior)));
  const risky = current
    .find((a) => a.method === "PF_COARSE")
    ?.singletons.join("、");
  const denial = current
    .find((a) => a.method === "VALUE")
    ?.singletons.join("、");
  return (
    <section>
      <div className="sectionHead">
        <h2>审批方还知道其他线索，会怎样？</h2>
        <Button
          onClick={() => {
            scope("ABC");
            transport("民航");
          }}
        >
          还原反例
        </Button>
      </div>
      <p>
        补充实验 S1 从 69 个已穷举的上下文中读取结果，阈值固定为
        2。默认审批方已掌握甲等住宿，并排除了 D，只剩
        A、B、C。选择不同的先验集合和线路，观察各策略送出的信息。
      </p>
      <div className="form">
        <label>
          审批方实际认为可能的地点
          <Select
            value={prior}
            onChange={scope}
            options={choices.map((value) => ({ value, label: value }))}
          />
        </label>
        <label>
          查询分区
          <Select
            value={route}
            onChange={transport}
            options={["铁路", "民航", "客运"].map((value) => ({
              value,
              label: value,
            }))}
          />
        </label>
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>策略</th>
              <th>相同输出对应的可能地点</th>
              <th>能定位的地点</th>
              <th>代算次数</th>
            </tr>
          </thead>
          <tbody>
            {current.map((a) => (
              <tr
                key={a.method}
                className={a.method === "PF_KNOWN" ? "focus" : ""}
              >
                <td>{methods[a.method]}</td>
                <td>
                  {Object.entries(a.classes)
                    .map(
                      ([v, p]) =>
                        (v === "核验一致" ? "仅核验" : v + " 区") + " → " + p,
                    )
                    .join("　")}
                </td>
                <td className={a.singletons.length ? "bad" : "ok"}>
                  {a.singletons.join("、") || "无"}
                </td>
                <td>
                  {a.prior.length - a.exposed} / {a.prior.length}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        {risky
          ? "遗漏审批方的额外线索时，可定位到 " + risky + "。"
          : "当前例子中，只按等级估计也未出现唯一定位。"}
        {denial
          ? "只在真实答案危险时改用核验，接收方看到代算动作就能确定 " +
            denial +
            "。"
          : "此例未从选择动作本身得到唯一地点。"}{" "}
        每个可能地点假定封签一致。这里的输入只用于协议演示，不改变已运行的报销任务。
      </p>
    </section>
  );
}
