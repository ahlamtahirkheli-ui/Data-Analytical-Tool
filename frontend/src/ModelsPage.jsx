import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { apiGet } from "./api";
import { AXIS, BAR_CURSOR, COLOURS, GRID, TOOLTIP } from "./chartStyle";
import Stat from "./Stat";
import "./Overview.css";

const SHORT = { linear: "Linear Regression", forest: "Random Forest" };

export default function ModelsPage() {
  const [state, setState] = useState({ loading: true, error: "", compare: null, cross: null, crossError: "" });

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      apiGet("/models/compare"),
      apiGet("/forecast/mobile/crosscheck")
        .then((cross) => ({ cross, crossError: "" }))
        .catch((err) => ({ cross: null, crossError: err.message })),
    ])
      .then(([compare, crossResult]) => {
        if (!cancelled) setState({ loading: false, error: "", compare, ...crossResult });
      })
      .catch((err) => {
        if (!cancelled) setState({ loading: false, error: err.message, compare: null, cross: null, crossError: "" });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (state.loading) {
    return <section className="card"><p>Loading model results...</p></section>;
  }
  if (state.error) {
    return <div className="alert error" role="alert">{state.error}</div>;
  }

  const { compare, cross, crossError } = state;
  const rows = compare.table.map((r) => ({ name: SHORT[r.key] || r.model, key: r.key, R2: r.R2 }));
  const best = rows.find((r) => r.key === compare.best);

  return (
    <>
      <section className="card">
        <h2>Which model predicts best?</h2>
        <p>
          Both models (Linear Regression and Random Forest) were trained on earlier years and then tested on later years they had not seen. A score closer to 1
          means better predictions.
        </p>
        <div className="stats">
          <Stat label="Best model" value={best.name} />
          <Stat label="Score (R²)" value={best.R2} />
        </div>
        <figure aria-label="Bar chart comparing the scores of the two models">
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={rows} margin={{ top: 20, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid stroke={GRID} vertical={false} />
              <XAxis dataKey="name" stroke={AXIS} tick={{ fill: AXIS }} />
              <YAxis domain={[0, 1]} stroke={AXIS} tick={{ fill: AXIS }} />
              <Tooltip {...TOOLTIP} cursor={BAR_CURSOR} formatter={(v) => [v, "R²"]} />
              <Bar dataKey="R2" name="R²" fill={COLOURS[0]}>
                <LabelList dataKey="R2" position="top" fill={AXIS} fontSize={12} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <figcaption>{compare.note} Higher is better.</figcaption>
        </figure>
      </section>

      
    </>
  );
}