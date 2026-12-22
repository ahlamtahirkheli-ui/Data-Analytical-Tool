import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { apiGet } from "./api";
import { AXIS, BAR_CURSOR, GRID } from "./chartStyle";
import "./Overview.css";
import "./Target.css";

const SEGMENT_COLOURS = {
  "Emerging (low use, fast growth)": "#e07b00",
  "Slower-growing (low use, slower growth)": "#c0392b",
  "Lagging (no 2014 baseline)": "#7f7f7f",
  Middle: "#1f77b4",
  "Established leader": "#2ca02c",
};
const countryColour = (segment) => SEGMENT_COLOURS[segment] || "#1f77b4";
const groupColour = (segment) =>
  segment.startsWith("Emerging") ? "#e07b00"
    : segment.startsWith("Slower") ? "#c0392b"
      : segment.startsWith("Strong") ? "#2ca02c" : "#1f77b4";

function CountryTip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const c = payload[0].payload;
  return (
    <div className="tip">
      <strong>{c.country}</strong>
      <div>Use in 2020: {c.usage}%</div>
      <div>Gap to EU27: {c.gap_to_eu27} points</div>
      <div>{c.segment}</div>
    </div>
  );
}

function GroupTip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const g = payload[0].payload;
  return (
    <div className="tip">
      <strong>{g.group}</strong>
      <div>Use in 2020: {g.usage}%</div>
      <div>Growth 2014-2020: {g.relative_growth_pct}% of the 2014 level</div>
      <div>{g.segment}</div>
    </div>
  );
}

export default function TargetPage() {
  const [state, setState] = useState({ loading: true, error: "", data: null });

  useEffect(() => {
    let cancelled = false;
    apiGet("/target/markets")
      .then((data) => {
        if (!cancelled) setState({ loading: false, error: "", data });
      })
      .catch((err) => {
        if (!cancelled) setState({ loading: false, error: err.message, data: null });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (state.loading) {
    return <section className="card"><p>Loading target markets...</p></section>;
  }
  if (state.error) {
    return <div className="alert error" role="alert">{state.error}</div>;
  }

  const { countries, groups } = state.data;
  const eu27 = countries.length ? Number((countries[0].usage - countries[0].gap_to_eu27).toFixed(2)) : 0;
  const lagging = countries.filter((c) => c.tier === "Lagging");
  const segmentsShown = [...new Set(lagging.map((c) => c.segment))];
  const xMax = Math.ceil(Math.max(eu27, ...lagging.map((c) => c.usage), 0) / 10) * 10 + 10;
  const groupsByUse = [...groups].sort((a, b) => a.usage - b.usage);
  const groupMax = Math.ceil(Math.max(...groupsByUse.map((g) => g.usage), 0) / 10) * 10 + 10;

  return (
    <>
      <section className="card">
        <h2>Lagging countries</h2>
        <ul className="legend" aria-label="Colour key">
          {segmentsShown.map((s) => (
            <li key={s}><span className="swatch" style={{ background: countryColour(s) }} />{s}</li>
          ))}
        </ul>
        <figure aria-label="Bar chart of use in 2020 for the lagging countries">
          <ResponsiveContainer width="100%" height={Math.max(220, lagging.length * 34 + 70)}>
            <BarChart data={lagging} layout="vertical" margin={{ top: 20, left: 10, right: 60 }}>
              <CartesianGrid stroke={GRID} horizontal={false} />
              <XAxis type="number" domain={[0, xMax]} stroke={AXIS} tick={{ fill: AXIS }} unit="%" />
              <YAxis type="category" dataKey="country" width={170} stroke={AXIS} tick={{ fill: AXIS, fontSize: 12 }} />
              <Tooltip content={<CountryTip />} cursor={BAR_CURSOR} />
              <ReferenceLine x={eu27} stroke={AXIS} strokeDasharray="4 4"
                             label={{ value: `EU27 ${eu27}%`, position: "top", fill: AXIS, fontSize: 12 }} />
              <Bar dataKey="usage">
                {lagging.map((c) => <Cell key={c.country} fill={countryColour(c.segment)} />)}
                <LabelList dataKey="usage" position="right" formatter={(v) => `${v}%`} fill={AXIS} fontSize={12} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <figcaption>
            Internet storage use among all individuals in 2020, for the lowest third of countries. The dashed line is the EU27 average.
          </figcaption>
        </figure>
      </section>

      <section className="card">
        <h2>Which groups of people to target?</h2>
        <ul className="legend" aria-label="Colour key">
          <li><span className="swatch" style={{ background: "#e07b00" }} />Emerging (low use, fast growth)</li>
          <li><span className="swatch" style={{ background: "#c0392b" }} />Slower-growing (low use)</li>
          <li><span className="swatch" style={{ background: "#2ca02c" }} />Strong (high use, fast growth)</li>
          <li><span className="swatch" style={{ background: "#1f77b4" }} />Established (high use, slower growth)</li>
        </ul>
        <figure aria-label="Bar chart of use in 2020 for each group of people">
          <ResponsiveContainer width="100%" height={groupsByUse.length * 42 + 70}>
            <BarChart data={groupsByUse} layout="vertical" margin={{ top: 10, left: 10, right: 60 }}>
              <CartesianGrid stroke={GRID} horizontal={false} />
              <XAxis type="number" domain={[0, groupMax]} stroke={AXIS} tick={{ fill: AXIS }} unit="%" />
              <YAxis type="category" dataKey="group" width={190} stroke={AXIS} tick={{ fill: AXIS, fontSize: 12 }} />
              <Tooltip content={<GroupTip />} cursor={BAR_CURSOR} />
              <Bar dataKey="usage">
                {groupsByUse.map((g) => <Cell key={g.group} fill={groupColour(g.segment)} />)}
                <LabelList dataKey="usage" position="right" formatter={(v) => `${v}%`} fill={AXIS} fontSize={12} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <figcaption>
            Internet storage use in 2020, lowest first. Orange bars are groups that also grew fastest since 2014, so they are
            the clearest groups to target.
          </figcaption>
        </figure>
      </section>
    </>
  );
}