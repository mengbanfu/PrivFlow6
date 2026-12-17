// Build a local, operator-readable summary. Never serialize the original
// application, city labels, prompt digests, grant handles or raw choices.
type Call = { model: string; tokens: number; cached: boolean; ms: number };
type Event = {
  src: string;
  to: string;
  channel: string;
  action: string;
  fields: string[];
  forbidden: string[];
  before: string;
  after: string;
};
type RecordItem = {
  policy: string;
  profile: string;
  k: number;
  ms: number;
  remaining: number;
  result: { error?: string };
  calls: Call[];
  events: Event[];
};

export function exportAudit(records: RecordItem[], source: string) {
  const report = {
    version: "privflow-audit-1",
    source,
    exportedAt: new Date().toISOString(),
    notice:
      "合成演示的本地摘要。时间为导出时刻。文件没有数字签名，不能替代原始实验轨迹。",
    policies: records.map((item) => ({
      policy: item.policy,
      profile: item.profile,
      k: item.k,
      completed: !item.result.error,
      elapsedMs: item.ms,
      minCandidates: item.remaining,
      calls: item.calls.map(({ model, tokens, cached, ms }, i) => ({
        role: (item.profile === "five" || item.profile === "five_dual"
          ? ["行程", "复核", "财务", "审批", "归档"]
          : ["行程", "财务", "审批"])[i],
        model,
        tokens,
        cached,
        ms,
      })),
      events: item.events.map(
        ({ src, to, channel, action, fields, forbidden, before, after }) => ({
          src,
          to,
          channel,
          action,
          fields,
          forbidden,
          beforeCount: before.length,
          afterCount: after.length,
        }),
      ),
    })),
  };
  const link = document.createElement("a");
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], {
      type: "application/json;charset=utf-8",
    }),
  );
  link.href = url;
  link.download = "PrivFlow-" + source + "-" + Date.now() + ".json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}
