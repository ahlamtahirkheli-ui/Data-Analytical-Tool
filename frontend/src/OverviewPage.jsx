import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { apiGet } from "./api";
import { AXIS, BAR_CURSOR, COLOURS, GRID, LINE_CURSOR, TOOLTIP } from "./chartStyle";
import Stat from "./Stat";
import "./Overview.css";

const EU27 = "European Union - 27 countries (from 2020)";
const shortName = (geo) => (geo === EU27 ? "EU27 average" : geo);

function trendRows(series) {
  const years = new Set();
  Object.values(series).forEach((rows) => rows.forEach((r) => years.add(r.year)));
  return [...years]
    .sort((a, b) => a - b)
    .map((year) => {
      const row = { year };
      Object.entries(series).forEach(([geo, rows]) => {
        const hit = rows.find((r) => r.year === year);
        row[shortName(geo)] = hit ? hit.value : null;
      });
      return row;
    });
}

// Axis label for the age groups: the winner is larger, bold and marked "Winner".
function AgeTick({ x, y, payload, winner }) {
  const isWinner = payload.value === winner;
  return (
    <g transform={`translate(${x},${y})`}>
      <text dy={16} textAnchor="middle" fontSize={isWinner ? 15 : 12} fontWeight={isWinner ? 700 : 400}
            style={{ fill: isWinner ? "var(--text)" : AXIS }}>{payload.value}</text>
      {isWinner && (
        <text dy={34} textAnchor="middle" fontSize={12} fontWeight={700} style={{ fill: COLOURS[0] }}>Winner</text>
      )}
    </g>
  );
}

export default function OverviewPage() {
  const [state, setState] = useState({ loading: true, error: "", data: null });

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      apiGet("/analysis/country-growth?top=10"),
      apiGet("/analysis/age-growth"),
      apiGet("/eda/trend?top=5"),
      apiGet("/eda/summary"),
    ])
      .then(([q1, q2, trend, summary]) => {
        if (!cancelled) setState({ loading: false, error: "", data: { q1, q2, trend, summary } });
      })
      .catch((err) => {
        if (!cancelled) setState({ loading: false, error: err.message, data: null });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (state.loading) {
    return <section className="card"><p>Loading results...</p></section>;
  }
  if (state.error) {
    return <div className="alert error" role="alert">{state.error}</div>;
  }

  const { q1, q2, trend, summary } = state.data;
  const top = q1.ranking[0];
  const jump = summary.biggest_jumps[0];
  const ageTable = [...q2.table].sort((a, b) => a.age_group.localeCompare(b.age_group));
  const byAverage = [...q2.table].sort((a, b) => b.avg_country_increase - a.avg_country_increase)[0];
  const methodsDisagree = byAverage.age_group !== q2.winner;
  const lines = Object.keys(trend.series).map(shortName);

  return (
    <>
      <section className="card">
        <h2>Q1) Which country had the largest increase in storage use, 2014-2020?</h2>
        <div className="stats">
          <Stat label="Largest increase" value={q1.winner} />
          <Stat label="Increase" value={`+${q1.increase} points`} />
          <Stat label="Usage 2014 to 2020" value={`${top.usage_2014}% to ${top.usage_2020}%`} />
        </div>
        <figure aria-label="Bar chart of the ten largest increases">
          <ResponsiveContainer width="100%" height={360}>
            <BarChart data={q1.ranking} layout="vertical" margin={{ left: 10, right: 50 }}>
              <CartesianGrid stroke={GRID} horizontal={false} />
              <XAxis type="number" stroke={AXIS} tick={{ fill: AXIS }} />
              <YAxis type="category" dataKey="geo" width={150} stroke={AXIS} tick={{ fill: AXIS, fontSize: 12 }} />
              <Tooltip {...TOOLTIP} cursor={BAR_CURSOR} formatter={(v) => [`${v} points`, "Increase"]} />
              <Bar dataKey="increase" name="Increase (percentage points)" fill={COLOURS[0]}>
                <LabelList dataKey="increase" position="right" formatter={(v) => `+${v}`} fill={AXIS} fontSize={12} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <figcaption>Increase in percentage points of individuals using internet storage. Source: Eurostat isoc_cicci_use.</figcaption>
        </figure>
        
        
      </section>

      <section className="card">
        <h2>Q2) Which age group had the biggest increase, 2019-2020?</h2>
        <div className="stats">
          <Stat label="Biggest rise (EU27 overall)" value={q2.winner} />
          <Stat label="Increase" value={`+${q2.table[0].eu27_increase} points`} />
          <Stat label="Biggest rise (country average)" value={byAverage.age_group} />
          <Stat label="Increase" value={`+${byAverage.avg_country_increase} points`} />
        </div>
        <figure aria-label={`Bar chart of the increase for each age group. The winner is ${q2.winner}.`}>
          <ResponsiveContainer width="100%" height={340}>
            <BarChart data={ageTable} margin={{ top: 20, right: 20, left: 0, bottom: 25 }}>
              <CartesianGrid stroke={GRID} vertical={false} />
              <XAxis dataKey="age_group" height={55} stroke={AXIS} tick={<AgeTick winner={q2.winner} />} />
              <YAxis stroke={AXIS} tick={{ fill: AXIS }} />
              <Tooltip {...TOOLTIP} cursor={BAR_CURSOR} formatter={(v) => `${v} points`} />
              <Legend />
              <Bar dataKey="eu27_increase" name="EU27 overall" fill={COLOURS[0]}>
                {ageTable.map((r) => (
                  <Cell key={r.age_group} fill={COLOURS[0]} fillOpacity={r.age_group === q2.winner ? 1 : 0.35} />
                ))}
                <LabelList dataKey="eu27_increase" position="top" formatter={(v) => `+${v}`} fill={AXIS} fontSize={12} />
              </Bar>
              <Bar dataKey="avg_country_increase" name="Average of countries" fill={COLOURS[1]}>
                {ageTable.map((r) => (
                  <Cell key={r.age_group} fill={COLOURS[1]} fillOpacity={r.age_group === q2.winner ? 1 : 0.35} />
                ))}
                <LabelList dataKey="avg_country_increase" position="top" formatter={(v) => `+${v}`} fill={AXIS} fontSize={12} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <figcaption>
            Increase in percentage points from 2019 to 2020. The winning age group ({q2.winner}, on the EU27 measure) is
            highlighted and the others are faded.
          </figcaption>
        </figure>
        
      </section>

      <section className="card">
        <h2>Usage over time</h2>
        <figure aria-label="Line chart of storage use over time">
          <ResponsiveContainer width="100%" height={360}>
            <LineChart data={trendRows(trend.series)} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid stroke={GRID} />
              <XAxis dataKey="year" stroke={AXIS} tick={{ fill: AXIS }} />
              <YAxis stroke={AXIS} tick={{ fill: AXIS }} unit="%" />
              <Tooltip {...TOOLTIP} cursor={LINE_CURSOR} formatter={(v) => (v == null ? "no data" : `${v}%`)} />
              <Legend />
              {lines.map((name, i) => (
                <Line key={name} type="monotone" dataKey={name} stroke={COLOURS[i % COLOURS.length]}
                      strokeWidth={name === "EU27 average" ? 3.5 : 2} dot connectNulls={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
          <figcaption>EU27 average and the five fastest-growing countries. Gaps in a line mean the data is missing for that year.</figcaption>
        </figure>
      </section>
    </>
  );
}