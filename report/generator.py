"""
Report Generator — Creates a premium HTML report with:
  • Trust score timeline chart (inline SVG)
  • Session duration and timing
  • Violation summary with severity bars
  • Full violation log with evidence links
  • Evidence gallery, webcam snapshots, screen captures
  • Session recording video embed
"""

import os
from datetime import datetime


class ReportGenerator:
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def generate(self, session_id, violations, trust_timeline=None,
                 trust_score=None, session_duration=None):
        """Generate HTML report. Returns path to the report file."""

        # Filter metadata
        METADATA_TYPES = {'SESSION_START', 'SESSION_END'}
        real_violations = [v for v in violations if v['type'] not in METADATA_TYPES]

        # Count by type
        type_counts = {}
        for v in real_violations:
            t = v['type']
            type_counts[t] = type_counts.get(t, 0) + 1

        total = len(real_violations)

        # Risk from trust score
        if trust_score is not None:
            if trust_score >= 85:
                risk, risk_color = "CLEAN", "#10b981"
            elif trust_score >= 65:
                risk, risk_color = "LOW", "#3b82f6"
            elif trust_score >= 40:
                risk, risk_color = "MEDIUM", "#f59e0b"
            else:
                risk, risk_color = "HIGH", "#ef4444"
        else:
            risk, risk_color = ("CLEAN", "#10b981") if total == 0 else \
                               ("LOW", "#3b82f6") if total < 5 else \
                               ("MEDIUM", "#f59e0b") if total < 15 else \
                               ("HIGH", "#ef4444")

        # Duration formatting
        duration_str = "N/A"
        if session_duration:
            mins = int(session_duration // 60)
            secs = int(session_duration % 60)
            duration_str = f"{mins}m {secs}s"

        # Gather images
        webcam_dir = os.path.join(self.data_dir, "webcam")
        webcam_images = sorted(
            [f for f in os.listdir(webcam_dir) if f.endswith('.jpg')]
        ) if os.path.exists(webcam_dir) else []

        screen_dir = os.path.join(self.data_dir, "screen")
        screen_images = sorted(
            [f for f in os.listdir(screen_dir) if f.endswith('.png')]
        ) if os.path.exists(screen_dir) else []

        evidence_dir = os.path.join(self.data_dir, "evidence")
        evidence_images = sorted(
            [f for f in os.listdir(evidence_dir) if f.endswith('.jpg')]
        ) if os.path.exists(evidence_dir) else []

        # Video file
        video_file = None
        for ext in ('.mp4', '.avi'):
            candidate = os.path.join(self.data_dir, f"session_recording{ext}")
            if os.path.exists(candidate) and os.path.getsize(candidate) > 1000:
                video_file = f"session_recording{ext}"
                break

        # Build HTML
        html = self._build_html(
            session_id, real_violations, type_counts, total,
            risk, risk_color, webcam_images, screen_images,
            evidence_images, video_file, trust_timeline or [],
            trust_score or 100, duration_str
        )

        report_path = os.path.join(self.data_dir, "report.html")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html)

        print(f"📄 Report saved: {report_path}")
        return report_path

    def _build_trust_chart_svg(self, timeline, chart_w=700, chart_h=180):
        """Build an inline SVG trust score timeline chart."""
        if not timeline or len(timeline) < 2:
            return '<p class="empty">No trust score data available</p>'

        pad_l, pad_r, pad_t, pad_b = 50, 20, 20, 30
        plot_w = chart_w - pad_l - pad_r
        plot_h = chart_h - pad_t - pad_b

        max_elapsed = max(t['elapsed'] for t in timeline) or 1

        # Build polyline points
        points = []
        area_points = []
        for t in timeline:
            x = pad_l + (t['elapsed'] / max_elapsed) * plot_w
            y = pad_t + plot_h - (t['score'] / 100.0) * plot_h
            points.append(f"{x:.1f},{y:.1f}")
            area_points.append(f"{x:.1f},{y:.1f}")

        # Close area polygon
        last_x = pad_l + plot_w
        area_points.append(f"{last_x:.1f},{pad_t + plot_h:.1f}")
        area_points.append(f"{pad_l:.1f},{pad_t + plot_h:.1f}")

        # Color based on final score
        final_score = timeline[-1]['score']
        if final_score >= 80:
            line_color, fill_color = "#10b981", "rgba(16,185,129,0.15)"
        elif final_score >= 50:
            line_color, fill_color = "#f59e0b", "rgba(245,158,11,0.15)"
        else:
            line_color, fill_color = "#ef4444", "rgba(239,68,68,0.15)"

        # Y-axis labels
        y_labels = ""
        for val in [0, 25, 50, 75, 100]:
            y = pad_t + plot_h - (val / 100.0) * plot_h
            y_labels += f'<text x="{pad_l - 8}" y="{y + 4}" text-anchor="end" fill="#64748b" font-size="10">{val}</text>'
            y_labels += f'<line x1="{pad_l}" y1="{y}" x2="{pad_l + plot_w}" y2="{y}" stroke="rgba(255,255,255,0.04)" stroke-width="1"/>'

        # X-axis time labels (show ~5 labels)
        x_labels = ""
        step = max(1, len(timeline) // 5)
        for i in range(0, len(timeline), step):
            t = timeline[i]
            x = pad_l + (t['elapsed'] / max_elapsed) * plot_w
            x_labels += f'<text x="{x}" y="{pad_t + plot_h + 18}" text-anchor="middle" fill="#64748b" font-size="10">{t["time"]}</text>'

        # Violation event markers
        markers = ""
        for t in timeline:
            if t['event'] not in ('SESSION_START', 'SESSION_END', 'RECOVERY'):
                x = pad_l + (t['elapsed'] / max_elapsed) * plot_w
                y = pad_t + plot_h - (t['score'] / 100.0) * plot_h
                markers += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#ef4444" opacity="0.8"/>'

        return f'''<svg width="{chart_w}" height="{chart_h}" xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,sans-serif;">
  {y_labels}
  {x_labels}
  <polygon points="{' '.join(area_points)}" fill="{fill_color}"/>
  <polyline points="{' '.join(points)}" fill="none" stroke="{line_color}" stroke-width="2" stroke-linejoin="round"/>
  {markers}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>
  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>
</svg>'''

    def _build_timeline_html(self, violations):
        """Build a visual event timeline."""
        if not violations:
            return '<p class="empty">No events to display</p>'

        items = ""
        for v in violations[:40]:  # cap at 40 for readability
            emoji = self._emoji(v['type'])
            sev = self._severity(v['type'])
            time_str = v['timestamp'][11:19] if len(v['timestamp']) > 19 else v['timestamp']
            items += f'''<div class="tl-item">
  <div class="tl-dot {sev}"></div>
  <div class="tl-content">
    <span class="tl-time">{time_str}</span>
    <span class="badge {sev}">{v['type']}</span>
    <span class="tl-msg">{v['message'][:80]}</span>
  </div>
</div>\n'''
        return items

    def _build_html(self, session_id, violations, type_counts, total,
                    risk, risk_color, webcam_images, screen_images,
                    evidence_images, video_file, trust_timeline,
                    trust_score, duration_str):

        # Violation table rows
        rows = ""
        for v in violations:
            emoji = self._emoji(v['type'])
            sev = self._severity(v['type'])
            time_str = v['timestamp'][11:19] if len(v['timestamp']) > 19 else v['timestamp']
            msg = v['message']
            if v.get('screenshot_path'):
                msg += f' &nbsp;<a href="{v["screenshot_path"]}" target="_blank" class="ev-link">📎 Evidence</a>'
            rows += f'<tr><td>{emoji}</td><td><span class="badge {sev}">{v["type"]}</span></td><td>{msg}</td><td class="time">{time_str}</td></tr>\n'

        # Type bars
        bars = ""
        max_c = max(type_counts.values()) if type_counts else 1
        colors = ['#3b82f6','#ef4444','#f59e0b','#8b5cf6','#10b981','#ec4899','#06b6d4','#f97316','#6366f1','#14b8a6','#e11d48']
        for i, (t, c) in enumerate(sorted(type_counts.items(), key=lambda x: -x[1])):
            pct = (c / max_c) * 100
            clr = colors[i % len(colors)]
            bars += f'<div class="bar-row"><div class="bar-info"><span>{t}</span><span class="bar-num">{c}</span></div><div class="bar-bg"><div class="bar-fill" style="width:{pct}%;background:{clr}"></div></div></div>\n'

        # Galleries
        wcam = ''.join(f'<img src="webcam/{f}" alt="webcam" loading="lazy">' for f in webcam_images[:20])
        scrn = ''.join(f'<img src="screen/{f}" alt="screen" loading="lazy">' for f in screen_images[:12])
        evid = ''.join(
            f'<div class="ev-card"><img src="evidence/{f}" alt="evidence" loading="lazy">'
            f'<div class="ev-label">{f.rsplit(".", 1)[0]}</div></div>'
            for f in evidence_images[:20]
        )

        empty_table = '<tr><td colspan="4" class="empty">No violations recorded ✅</td></tr>'
        empty_gallery = '<p class="empty">No captures available</p>'

        # Trust chart
        trust_chart_svg = self._build_trust_chart_svg(trust_timeline)

        # Event timeline
        event_timeline = self._build_timeline_html(violations)

        # Video section
        video_section = ""
        if video_file:
            video_section = f'''
<div class="panel"><div class="panel-hd">🎬 Session Recording</div>
<div style="padding:16px 24px;">
<video controls width="100%" style="border-radius:8px;border:1px solid rgba(255,255,255,.06);">
<source src="{video_file}">
</video>
<p style="color:#64748b;font-size:12px;margin-top:8px;">Side-by-side: screen (left) + webcam (right)</p>
</div></div>'''

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Proctor Report — {session_id}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Inter',sans-serif;background:#0a0e1a;color:#f1f5f9;padding:32px;min-height:100vh}}
.header{{text-align:center;margin-bottom:40px}}
.header h1{{font-size:28px;font-weight:800;margin-bottom:8px}}
.header p{{color:#64748b;font-size:14px}}
.risk{{display:inline-block;padding:6px 20px;border-radius:100px;font-weight:700;font-size:14px;color:#fff;background:{risk_color};margin-top:12px}}
.trust-big{{font-size:48px;font-weight:800;margin:8px 0}}
.stats{{display:grid;grid-template-columns:repeat(5,1fr);gap:16px;margin-bottom:32px}}
.stat{{background:rgba(17,24,39,.7);border:1px solid rgba(255,255,255,.06);border-radius:12px;padding:20px;text-align:center}}
.stat-val{{font-size:32px;font-weight:800}}
.stat-lbl{{color:#64748b;font-size:12px;margin-top:4px}}
.panel{{background:rgba(17,24,39,.7);border:1px solid rgba(255,255,255,.06);border-radius:12px;margin-bottom:24px;overflow:hidden}}
.panel-hd{{padding:16px 24px;border-bottom:1px solid rgba(255,255,255,.06);font-weight:600;font-size:15px}}
table{{width:100%;border-collapse:collapse}}
th{{text-align:left;padding:10px 24px;font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.5px;background:rgba(255,255,255,.02)}}
td{{padding:12px 24px;font-size:13px;border-bottom:1px solid rgba(255,255,255,.04)}}
.time{{color:#64748b;font-variant-numeric:tabular-nums}}
.badge{{padding:3px 10px;border-radius:6px;font-size:11px;font-weight:600}}
.high{{background:rgba(239,68,68,.15);color:#ef4444}}
.medium{{background:rgba(245,158,11,.15);color:#f59e0b}}
.low{{background:rgba(16,185,129,.15);color:#10b981}}
.bar-row{{margin:12px 24px}}
.bar-info{{display:flex;justify-content:space-between;font-size:13px;color:#94a3b8;margin-bottom:6px}}
.bar-num{{font-weight:700;color:#f1f5f9}}
.bar-bg{{height:8px;background:rgba(255,255,255,.04);border-radius:4px;overflow:hidden}}
.bar-fill{{height:100%;border-radius:4px}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;padding:16px 24px}}
.gallery img{{width:100%;border-radius:8px;border:1px solid rgba(255,255,255,.06)}}
.ev-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:16px;padding:16px 24px}}
.ev-card{{background:rgba(0,0,0,.3);border-radius:10px;overflow:hidden;border:1px solid rgba(255,255,255,.06)}}
.ev-card img{{width:100%;display:block}}
.ev-label{{padding:8px 12px;font-size:11px;color:#94a3b8;font-family:monospace;word-break:break-all}}
.ev-link{{color:#3b82f6;text-decoration:none;font-size:12px}}
.ev-link:hover{{text-decoration:underline}}
.empty{{text-align:center;color:#64748b;padding:40px!important}}
.footer{{text-align:center;color:#475569;font-size:12px;margin-top:40px;padding:20px}}
.trust-chart{{padding:16px 24px;text-align:center}}
.tl-item{{display:flex;align-items:flex-start;gap:12px;padding:8px 24px;border-bottom:1px solid rgba(255,255,255,.03)}}
.tl-dot{{width:10px;height:10px;border-radius:50%;margin-top:5px;flex-shrink:0}}
.tl-dot.high{{background:#ef4444}}
.tl-dot.medium{{background:#f59e0b}}
.tl-dot.low{{background:#10b981}}
.tl-content{{font-size:13px}}
.tl-time{{color:#64748b;font-variant-numeric:tabular-nums;margin-right:8px}}
.tl-msg{{color:#94a3b8;margin-left:8px}}
.two-col{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}
@media(max-width:900px){{.stats{{grid-template-columns:repeat(3,1fr)}}.two-col{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div class="header">
<h1>🛡️ SecureProctor — Exam Report</h1>
<p>Session: {session_id} &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; Duration: {duration_str}</p>
<div class="risk">Risk Level: {risk}</div>
</div>

<div class="stats">
<div class="stat"><div class="stat-val" style="color:{risk_color}">{trust_score}</div><div class="stat-lbl">Trust Score</div></div>
<div class="stat"><div class="stat-val" style="color:#ef4444">{total}</div><div class="stat-lbl">Total Violations</div></div>
<div class="stat"><div class="stat-val" style="color:#3b82f6">{len(type_counts)}</div><div class="stat-lbl">Violation Types</div></div>
<div class="stat"><div class="stat-val" style="color:#10b981">{len(webcam_images)}</div><div class="stat-lbl">Webcam Captures</div></div>
<div class="stat"><div class="stat-val" style="color:#8b5cf6">{len(evidence_images)}</div><div class="stat-lbl">Evidence Frames</div></div>
</div>

<div class="panel"><div class="panel-hd">📈 Trust Score Timeline</div>
<div class="trust-chart">{trust_chart_svg}</div></div>

<div class="two-col">
<div class="panel"><div class="panel-hd">📊 Violations by Type</div>{bars if bars else '<p class="empty">No data</p>'}</div>
<div class="panel"><div class="panel-hd">⏱️ Event Timeline</div>
<div style="max-height:400px;overflow-y:auto;">{event_timeline}</div></div>
</div>

{video_section}

<div class="panel"><div class="panel-hd">📋 Violation Log</div>
<table><thead><tr><th></th><th>Type</th><th>Details</th><th>Time</th></tr></thead>
<tbody>{rows if rows else empty_table}</tbody></table></div>

<div class="panel"><div class="panel-hd">🚨 Violation Evidence</div>
<div class="ev-grid">{evid if evid else empty_gallery}</div></div>

<div class="panel"><div class="panel-hd">📷 Webcam Snapshots</div>
<div class="gallery">{wcam if wcam else empty_gallery}</div></div>

<div class="panel"><div class="panel-hd">🖥️ Screen Captures</div>
<div class="gallery">{scrn if scrn else empty_gallery}</div></div>

<div class="footer">Generated by SecureProctor v2.0 — AI-Powered Examination Security — 11 Detection Modules</div>
</body></html>"""

    def _emoji(self, v_type):
        m = {
            'KEY_VIOLATION': '⌨️',
            'NO_FACE': '👤',
            'MULTIPLE_FACES': '👥',
            'FACE_MISMATCH': '🚨',
            'GAZE_AWAY': '👁️',
            'OBJECT_DETECTED': '📱',
            'HEAD_TURN': '🔄',
            'LIP_MOVEMENT': '👄',
            'BLINK_ANOMALY': '😐',
            'HAND_NEAR_EAR': '🖐️',
            'LIVENESS_FAIL': '🎭',
            'BEHAVIOR_ANOMALY': '🧠',
            'APPEARANCE_CHANGE': '👔',
        }
        return m.get(v_type, '⚠️')

    def _severity(self, v_type):
        if v_type in {'FACE_MISMATCH', 'MULTIPLE_FACES', 'OBJECT_DETECTED', 'LIVENESS_FAIL', 'APPEARANCE_CHANGE'}:
            return "high"
        if v_type in {'GAZE_AWAY', 'NO_FACE', 'KEY_VIOLATION', 'HEAD_TURN', 'LIP_MOVEMENT', 'HAND_NEAR_EAR', 'BEHAVIOR_ANOMALY'}:
            return "medium"
        return "low"
