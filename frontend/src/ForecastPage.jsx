import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { apiGet } from "./api";
import { AXIS, BAR_CURSOR, COLOURS, GRID, TOOLTIP } from "./chartStyle";
import Stat from "./Stat";
import "./Overview.css";
import "./Pages.css";

const YEARS = Array.from({ length: 10 }, (_, i) => 2021 + i);
const SHORT = { linear: "Linear Regression", forest: "Random Forest" };

export default function ForecastPage() {
  const [year, setYear] = useState(2023);
  const [result, setResult] = useState({ year: null, error: "", data: null });

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      apiGet(`/forecast/mobile?model=linear&year=${year}&top=40`),
      apiGet(`/forecast/mobile?model=forest&year=${year}&top=40`),
      apiGet("/models/compare"),
    ])
      .then(([lin, forest, compare]) => {
        if (!cancelled) setResult({ year, error: "", data: { lin, forest, compare } });
      })
      .catch((err) => {
        if (!cancelled) setResult({ year, error: err.message, data: null });
      });
    return () => {
      cancelled = true;
    };
  }, [year]);

  const loading = result.year !== year;

  let body;
  if (loading) {
    body = <p>Loading forecast...</p>;
  } else if (result.error) {
    body = <div className="alert error" role="alert">{result.error}</div>;
  } else {
    const { lin, forest, compare } = result.data;
    const forestBy = Object.fromEntries(forest.ranking.map((r) => [r.geo, r]));
    const rows = lin.ranking.slice(0, 10).map((r) => ({
      geo: r.geo, linear: r.predicted, forest: forestBy[r.geo] ? forestBy[r.geo].predicted : null,
    }));
    const capped = lin.ranking.filter((r) => r.raw_prediction > 100).length;

    body = (
      <>
       
        <div className="stats">
          <Stat label={`Top country (${SHORT.linear})`} value={lin.winner} />
          <Stat label={`Top country (${SHORT.forest})`} value={forest.winner} />
          <Stat label="Do the models agree on #1?" value={lin.winner === forest.winner ? "Yes" : "No"} />
          <Stat label="Recommended model" value={SHORT[compare.best] || compare.best} />
        </div>
        <figure aria-label={`Bar chart of the top ten countries forecast for ${year}`}>
          <ResponsiveContainer width="100%" height={420}>
            <BarChart data={rows} layout="vertical" margin={{ left: 10, right: 30 }}>
              <CartesianGrid stroke={GRID} horizontal={false} />
              <XAxis type="number" domain={[0, 100]} stroke={AXIS} tick={{ fill: AXIS }} unit="%" />
              <YAxis type="category" dataKey="geo" width={120} stroke={AXIS} tick={{ fill: AXIS, fontSize: 12 }} />
              <Tooltip {...TOOLTIP} cursor={BAR_CURSOR} formatter={(v) => (v == null ? "no forecast" : `${v}%`)} />
              <Legend />
              <Bar dataKey="linear" name={SHORT.linear} fill={COLOURS[0]} />
              <Bar dataKey="forest" name={SHORT.forest} fill={COLOURS[1]} />
            </BarChart>
          </ResponsiveContainer>
          <figcaption>Predicted % of individuals using mobile internet storage in {year}. Top 10 by the linear model.</figcaption>
        </figure>
        {capped > 0 && (
          <div className="alert warn">
            {capped} {capped === 1 ? "country's" : "countries'"} linear forecast went above 100% and was capped at 100%.
          </div>
        )}
      </>
    );
  }

  return (
    <section className="card">
      <h2>Q3) Which country is predicted to have the greatest mobile internet storage use?</h2>
      <div className="controls">
        <label htmlFor="year">Forecast year</label>
        <select id="year" value={year} onChange={(e) => setYear(Number(e.target.value))}>
          {YEARS.map((y) => <option key={y} value={y}>{y}</option>)}
        </select>
      </div>
      {body}
    </section>
  );
}