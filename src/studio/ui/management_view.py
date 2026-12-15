"""Model Management: which version is serving, every version's record, and the controls to
promote, roll back and retrain. Only owners and admins can change what serves; nothing here
happens automatically."""

from collections.abc import Callable
from typing import Any

import streamlit as st

from studio.ui.dash import is_admin, num, plain

TOLERATED = (404, 409, 422, 429)
STATUS_LABEL = {
    "production": "🟢 serving",
    "candidate": "🟡 candidate",
    "archived": "⚪ archived",
    "rejected": "🔴 rejected",
}
ACTION_LABEL = {
    "registered": "registered",
    "promoted": "promoted",
    "rolled_back": "rolled back",
    "rejected": "rejected",
}


def _why(out: Any) -> str:
    body = out if isinstance(out, dict) else {"detail": str(out)}
    detail = body.get("detail", "")
    if not isinstance(detail, str):
        detail = "; ".join(
            str(d.get("message", d)) if isinstance(d, dict) else str(d) for d in detail
        )
    return plain(detail)


def render(call: Callable[..., Any], me: dict[str, Any]) -> None:
    st.header("Model management")
    st.caption(
        "One version of each model serves predictions. A newer version must pass its checks "
        "and beat the serving one on the same unseen rows before it can replace it, and the "
        "old one is kept so you can go back."
    )
    models = call("GET", "/models")["models"]
    if not models:
        st.info("No models yet. Train one from “Data to model” or “Describe your goal”.")
        return
    st.dataframe(
        [
            {
                "model": m["name"],
                "predicts": m["target"],
                "type": m["task_type"],
                "serving": f"v{m['production_version']}" if m["production_version"] else "none",
                "versions": m["versions"],
                "waiting candidates": m["candidates"],
            }
            for m in models
        ],
        hide_index=True,
    )
    name = st.selectbox("Manage", [m["name"] for m in models], format_func=plain, key="mgmt_name")
    admin = is_admin(me)
    if not admin:
        st.caption("Only an owner or admin can promote, roll back or acknowledge alerts.")
    versions(call, name, admin)
    alerts(call, name, admin)
    retrain(call, name)
    history(call, name)


def versions(call: Callable[..., Any], name: str, admin: bool) -> None:
    rows = call("GET", f"/models/{name}/versions")["versions"]
    st.subheader("Versions")
    st.dataframe(
        [
            {
                "version": f"v{r['version']}",
                "status": STATUS_LABEL.get(r["status"], r["status"]),
                "passed checks": "yes" if r["gate_passed"] else "no",
                r["primary_metric"]: (r["metrics"] or {}).get(r["primary_metric"]),
                "vs serving model": (r["comparison"] or {}).get("note")
                or (r["comparison"] or {}).get("reason"),
                "created": r["created_at"][:16].replace("T", " "),
            }
            for r in rows
        ],
        hide_index=True,
    )
    if not admin:
        return
    candidates = [r for r in rows if r["status"] == "candidate"]
    archived = [r for r in rows if r["status"] == "archived"]
    prod = next((r for r in rows if r["status"] == "production"), None)

    if candidates:
        pick = st.selectbox(
            "Promote a candidate",
            [r["version"] for r in candidates],
            format_func=lambda v: f"v{v}",
            key="promote_v",
        )
        reason = st.text_input("Reason (kept in the history)", key="promote_reason")
        force = st.checkbox(
            "Override the comparison with the serving model (the passed checks are never "
            "overridden)",
            key="promote_force",
        )
        if st.button("Promote", type="primary"):
            status, out = call(
                "POST",
                f"/models/{name}/versions/{pick}/promote",
                json={"force": force, "reason": reason or None},
                tolerate=TOLERATED,
            )
            if status >= 400:
                st.error(_why(out))
                if isinstance(out, dict) and out.get("forceable"):
                    st.caption("An admin can tick the override box to promote anyway.")
            else:
                st.success(f"v{pick} is now serving.")
                st.rerun()
    if prod and archived:
        with st.expander("Roll back"):
            target = st.selectbox(
                "Go back to",
                [r["version"] for r in archived],
                format_func=lambda v: f"v{v}",
                key="rollback_v",
            )
            why = st.text_input("Reason (kept in the history)", key="rollback_reason")
            if st.button("Roll back"):
                status, out = call(
                    "POST",
                    f"/models/{name}/rollback",
                    json={"to_version": target, "reason": why or None},
                    tolerate=TOLERATED,
                )
                if status >= 400:
                    st.error(_why(out))
                else:
                    st.success(f"v{target} is serving again. v{prod['version']} is archived.")
                    st.rerun()


def alerts(call: Callable[..., Any], name: str, admin: bool) -> None:
    found = call("GET", f"/models/{name}/alerts")["alerts"]
    st.subheader("Alerts")
    if not found:
        st.caption("No open alerts.")
        return
    for a in found:
        icon = "❌" if a["severity"] == "critical" else "⚠️"
        left, right = st.columns([5, 1])
        left.markdown(f"{icon} {plain(a['message'])}  _({plain(a['status'])})_")
        if (
            admin
            and a["status"] == "open"
            and right.button("Acknowledge", key=f"ack{a['alert_id']}")
        ):
            status, out = call(
                "POST", f"/models/{name}/alerts/{a['alert_id']}/acknowledge", tolerate=TOLERATED
            )
            if status >= 400:
                st.error(_why(out))
            else:
                st.rerun()
    st.caption(
        "Acknowledging only marks an alert as seen. It clears itself when the problem goes "
        "away. Nothing is retrained or replaced automatically."
    )


def retrain(call: Callable[..., Any], name: str) -> None:
    st.subheader("Retraining")
    status, plan = call("GET", f"/models/{name}/retrain-check", tolerate=TOLERATED)
    if status >= 400:
        st.caption(_why(plan))
        return
    d = plan["decision"]
    if d["retrain"]:
        st.warning(f"Worth retraining: {plain(d['summary'])}")
    else:
        st.success(f"No need to retrain yet: {plain(d['summary'])}")
    st.caption(
        f"Serving version v{plan['base_version']} was trained on {num(d['old_rows'])} rows; the "
        f"newest data has {num(d['new_rows'])}."
    )
    for chk in d["checks"]:
        st.markdown(f"{'🔔' if chk['triggered'] else '•'} {plain(chk['message'])}")
    if st.button("Train a new version on the newest data", disabled=not d["retrain"]):
        status, out = call("POST", f"/models/{name}/retrain", json={}, tolerate=TOLERATED)
        if status >= 400:
            st.error(_why(out))
        else:
            st.success(
                f"Training started (job {out.get('job_id')}). When it finishes it appears above "
                "as a candidate; it does not replace the serving model until you promote it."
            )


def history(call: Callable[..., Any], name: str) -> None:
    events = call("GET", f"/models/{name}/history")["events"]
    if not events:
        return
    with st.expander("History"):
        st.dataframe(
            [
                {
                    "when": e["created_at"][:16].replace("T", " "),
                    "what": ACTION_LABEL.get(e["action"], e["action"]),
                    "version": f"v{e['version']}",
                    "from": f"v{e['from_version']}" if e["from_version"] else "",
                    "forced": "yes" if e["forced"] else "",
                    "reason": e["reason"],
                }
                for e in events
            ],
            hide_index=True,
        )
