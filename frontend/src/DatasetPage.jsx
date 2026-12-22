import Stat from "./Stat";
import "./Overview.css";

export default function DatasetPage({ info }) {
  const dataset = info && info.dataset;
  if (!dataset) {
    return <section className="card"><p>No dataset is loaded. Choose Upload to add one.</p></section>;
  }
  const mobileYears = dataset.mobile_years.length > 0 ? dataset.mobile_years.join(", ") : "none";
  return (
    <section className="card">
      <h2>Loaded Dataset</h2>
      <p>
        Eurostat table isoc_cicci_use: the share of people who use internet storage to save files, by country and by group of
        people.
      </p>
      <div className="stats">
        <Stat label="Sheets loaded" value={`${info.loaded_sheets} of 24`} />
        <Stat label={`Countries (${dataset.eu_members} EU, ${dataset.other_countries} other)`} value={dataset.countries} />
        <Stat label="Years" value={dataset.years} />
        <Stat label="Groups of people" value={dataset.groups.length} />
        <Stat label="Missing values" value={dataset.missing_values} />
        <Stat label="Flagged values" value={dataset.flagged_values} />
      </div>

      <h3>Groups of people</h3>
      <ul className="chips">
        {dataset.groups.map((g) => <li key={g}>{g}</li>)}
      </ul>

      {info.files.length > 0 && (
        <>
          <h3>Uploaded files</h3>
          <ul>
            {info.files.map((f) => <li key={f}>{f}</li>)}
          </ul>
        </>
      )}

      <h3>Good to know</h3>
      <ul>
        <li>Values are percentages of all the individuals in each group, for each country and year.</li>
        <li>
          Mobile internet users have data for {mobileYears} only, so forecasts for that group rest on very few years.
        </li>
        <li>Missing values are kept as missing, never filled in.</li>
        <li>
          Flagged values are marked by Eurostat, for example a break in the series or a low-reliability estimate. The missing
          and flagged counts are for the all-individuals sheet.
        </li>
      </ul>
    </section>
  );
}