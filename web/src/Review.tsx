import { useCallback, useEffect, useState } from "react";

import { artifactUrl, reviewApi, type Label, type ReviewItem } from "./api";

// Screenshots are taken with a 1280x800 viewport; boxes are placed in percent of that.
const VIEW_W = 1280;
const VIEW_H = 800;

function Item({ project, item, onSaved }: { project: string; item: ReviewItem; onSaved: () => void }) {
  const [hover, setHover] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const chosen = item.candidates.find((c) => c.selector === item.answer)?.tca_id ?? null;

  async function pick(tcaId: string) {
    setSaving(true);
    try {
      await reviewApi.answer(project, item, tcaId);
      setError("");
      onSaved();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  const cls = (id: string) => (id === chosen ? "chosen" : id === hover ? "active" : "");

  return (
    <section className="panel">
      <h2>
        {item.case} · {item.title}
      </h2>
      <p>
        <span className="kind">{item.phase === "precondition" ? `pre ${item.step}` : `step ${item.step}`}</span>{" "}
        <strong>{item.step_text}</strong>
      </p>
      <p className="muted small">
        Which element is “{item.target}”{item.context && ` in “${item.context}”`}? {item.error}
      </p>
      <div className="review-item">
        <div className="shot">
          {item.screenshot && <img src={artifactUrl(item.screenshot)} alt={`Page at ${item.case} ${item.phase} ${item.step}`} />}
          {item.candidates.map((c, i) => (
            <button
              key={c.tca_id}
              className={`box ${cls(c.tca_id)}`}
              style={{
                left: `${(c.x / VIEW_W) * 100}%`,
                top: `${(c.y / VIEW_H) * 100}%`,
                width: `${(c.w / VIEW_W) * 100}%`,
                height: `${(c.h / VIEW_H) * 100}%`,
              }}
              title={c.description}
              aria-label={`Candidate ${i + 1}: ${c.description}`}
              onMouseEnter={() => setHover(c.tca_id)}
              onMouseLeave={() => setHover(null)}
              onClick={() => pick(c.tca_id)}
              disabled={saving}
            >
              <span>{i + 1}</span>
            </button>
          ))}
        </div>
        <div className="picks">
          {item.candidates.map((c, i) => (
            <button
              key={c.tca_id}
              className={`pick ${cls(c.tca_id)}`}
              onMouseEnter={() => setHover(c.tca_id)}
              onMouseLeave={() => setHover(null)}
              onClick={() => pick(c.tca_id)}
              disabled={saving}
            >
              <span className="num">{i + 1}</span>
              <span>
                {c.description}
                <br />
                <span className="mono small muted">{c.selector}</span>
              </span>
              <span className="small muted">
                {c.tca_id === chosen ? "✓ chosen" : c.score > 0 ? c.score.toFixed(2) : ""}
              </span>
            </button>
          ))}
          {error && <p className="status critical">✕ {error}</p>}
          {chosen && <p className="status good small">✓ Saved. The next run uses this element.</p>}
        </div>
      </div>
    </section>
  );
}

export function Review({ project }: { project: string }) {
  const [items, setItems] = useState<ReviewItem[] | null>(null);
  const [labels, setLabels] = useState<Label[]>([]);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      const [q, l] = await Promise.all([reviewApi.queue(project), reviewApi.labels(project)]);
      setItems(q);
      setLabels(l);
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, [project]);

  useEffect(() => {
    load();
  }, [load]);

  if (error) return <p className="status critical">✕ {error}</p>;
  if (!items) return <p className="muted">Loading…</p>;

  const open = items.filter((i) => !i.answer).length;
  return (
    <>
      <section className="panel">
        <h2>Review queue</h2>
        <p className="muted">
          {items.length === 0
            ? "Nothing to review in the latest run."
            : `${open} of ${items.length} steps from the latest run need you to point at the right element. ` +
              "Pick it on the screenshot or in the list; next runs reuse your answer."}
        </p>
      </section>
      {items.map((item) => (
        <Item key={`${item.case}-${item.phase}-${item.step}-${item.action}`} project={project} item={item} onSaved={load} />
      ))}
      {labels.length > 0 && (
        <section className="panel">
          <h2>Saved answers</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Element</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {labels.map((l) => (
                  <tr key={l.id}>
                    <td>
                      {l.case} · {l.step_text}
                    </td>
                    <td className="mono small">{l.selector}</td>
                    <td>
                      <button className="secondary" onClick={() => reviewApi.forget(project, l.id).then(load)}>
                        Forget
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
