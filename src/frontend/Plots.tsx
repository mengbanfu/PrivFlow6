import { useEffect, useRef } from "react";
import { init, use } from "echarts/core";
import { ScatterChart } from "echarts/charts";
import { TooltipComponent, GridComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
use([ScatterChart, TooltipComponent, GridComponent, CanvasRenderer]);
export default function Plot({ rows }: { rows: any[] }) {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!rows.length) return;
    const graph = init(root.current!);
    const pts = rows.map((x) => [
      +((1 - x.plr) * 100).toFixed(2),
      +(x.tsr * 100).toFixed(2),
      x.policy,
    ]);
    const groups = new Map<string, any>();
    pts.forEach((p) => {
      const key = p.slice(0, 2).join(",");
      if (groups.has(key)) groups.get(key)[2] += " / " + p[2];
      else groups.set(key, p);
    });
    const items = Array.from(groups.values());
    // Place labels in separate rows at the right edge when methods share the same accuracy.
    const abbreviated = (s: string) =>
      s.replace("DELEGATE", "代算").replace("B3 / B4 / B5", "B3–B5");
    const mobile = (root.current?.clientWidth ?? 0) < 600;
    function labelPosition(p: any) {
      if (p[2].includes("B3")) return "top";
      if (p[2].includes("PF") && mobile) return "bottom";
      return p[0] > 75 ? "left" : "right";
    }
    function offset(p: any) {
      if (p[2].includes("PF") && mobile) return 17;
      if (p[2].includes("B1") && mobile) return 6;
      if (
        p[0] < 5 &&
        p[1] < 100 &&
        items.some(
          (a) => a !== p && a[0] === p[0] && a[1] > p[1] && a[1] - p[1] < 4,
        )
      )
        return 12;
      if (p[0] > 70 && p[1] !== 100 && p[1] > 96 && !mobile) return 16;
      return 0;
    }
    graph.setOption({
      animation: !matchMedia("(prefers-reduced-motion: reduce)").matches,
      textStyle: {
        fontFamily: '"Segoe UI","Noto Sans SC","Microsoft YaHei",sans-serif',
        color: "#435e69",
      },
      grid: { left: 52, top: 51, right: mobile ? 22 : 46, bottom: 55 },
      tooltip: {
        formatter: (x: any) =>
          x.data.value[2] +
          "<br/>未检出泄露 " +
          x.data.value[0] +
          "%<br/>任务正确 " +
          x.data.value[1] +
          "%",
      },
      xAxis: {
        name: "未检出泄露的任务比例（%）",
        nameLocation: "middle",
        nameGap: 28,
        min: 0,
        max: 100,
      },
      yAxis: {
        name: "任务正确率（%）",
        nameLocation: "middle",
        nameGap: 34,
        min: Math.max(0, Math.floor(Math.min(...pts.map((x) => x[1])) - 4)),
        max: 100,
      },
      series: [
        {
          type: "scatter",
          symbolSize: mobile ? 9 : 11,
          data: items.map((p) => ({
            value: p,
            label: {
              show: true,
              formatter: abbreviated(p[2]),
              offset: [p[2].includes("PF") && mobile ? -15 : 0, offset(p)],
              fontSize: mobile ? 11 : 13,
              position: labelPosition(p),
              color: "#1c3954",
            },
            itemStyle: { color: p[2].includes("PF") ? "#08776b" : "#496da9" },
          })),
        },
      ],
    });
    const obs = new ResizeObserver(() => graph.resize());
    obs.observe(root.current!);
    return () => {
      obs.disconnect();
      graph.dispose();
    };
  }, [rows]);
  return <div style={{ height: 320 }} ref={root} />;
}
