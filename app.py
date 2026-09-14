# app.py
import math
from plotly.subplots import make_subplots
import dash
from dash import Dash, dcc, html, Input, Output, State, ctx
import numpy as np
import plotly.graph_objects as go

from src.tsp_core import TSPGraph
from src.exact import solve_exact, MAX_EXACT_N
from src.sa import solve_sa
from src.ga import solve_ga

CANVAS_X_RANGE = [0, 800]
CANVAS_Y_RANGE = [0, 500]
BG_COLOR = "#f8fafc"

ALGO_LABELS = {"exact": "Точный (Held-Karp)", "sa": "Имитация отжига", "ga": "Генетический"}
ROUTE_COLORS = {"exact": "#dc2626", "sa": "#16a34a", "ga": "#9333ea"}
CELL_STYLE = {"border": "1px solid #d1d5db", "padding": "6px 12px", "textAlign": "left"}

app = Dash(__name__)


def add_point(points: list, click_data: dict) -> list:
    """Extract (x, y) from a Plotly clickData event and append to the points list.
    Rejects malformed/empty clickData and non-finite coordinates (NaN, inf) at the
    source, so no downstream consumer (algorithms, figures, table) ever sees bad data."""
    if not click_data or not click_data.get("points"):
        return points
    p = click_data["points"][0]
    try:
        x, y = float(p["x"]), float(p["y"])
    except (KeyError, TypeError, ValueError):
        return points
    if not (math.isfinite(x) and math.isfinite(y)):
        return points
    return points + [[x, y]]


KNOWN_ALGORITHMS = {"exact", "sa", "ga"}


def run_algorithms(points: list, selected: list, seed: int | None = None) -> dict:
    """Run the selected solvers against the given points. Returns a JSON-safe results dict."""
    if len(points) < 2:
        return {"algorithms": {}, "warnings": ["Нужно минимум 2 точки."]}

    unknown = [s for s in selected if s not in KNOWN_ALGORITHMS]
    graph = TSPGraph(points)
    results = {}
    warnings = [f"Неизвестный алгоритм: {name}." for name in unknown]

    if "exact" in selected:
        if graph.n > MAX_EXACT_N:
            warnings.append(f"Точный метод пропущен: точек {graph.n} > {MAX_EXACT_N}.")
        else:
            r = solve_exact(graph.dist_matrix)
            results["exact"] = {
                "path": [int(i) for i in r["path"]],
                "length": r["length"],
                "time_seconds": r["time_seconds"],
            }

    if "sa" in selected:
        r = solve_sa(graph.dist_matrix, seed=seed)
        results["sa"] = {
            "path": [int(i) for i in r["path"]],
            "length": r["length"],
            "time_seconds": r["time_seconds"],
            "history": [float(h) for h in r["history"]],
        }

    if "ga" in selected:
        r = solve_ga(graph.dist_matrix, seed=seed)
        results["ga"] = {
            "path": [int(i) for i in r["path"]],
            "length": r["length"],
            "time_seconds": r["time_seconds"],
            "history": [float(h) for h in r["history"]],
        }

    return {"algorithms": results, "warnings": warnings}


def _background_trace() -> go.Heatmap:
    """
    Plotly's clickData only fires on clicks that land on an existing trace point —
    an empty canvas produces no click events at all. This invisible heatmap (same
    color as the plot background) covers the whole canvas so every click lands on
    *something*, giving us (x, y) anywhere, not just on already-placed cities.
    """
    x_bins = np.linspace(*CANVAS_X_RANGE, 41)
    y_bins = np.linspace(*CANVAS_Y_RANGE, 26)
    z = np.zeros((len(y_bins), len(x_bins)))
    return go.Heatmap(
        x=x_bins, y=y_bins, z=z,
        showscale=False,
        hoverinfo="none",
        xgap=0, ygap=0,
        colorscale=[[0, BG_COLOR], [1, BG_COLOR]],
        zmin=0, zmax=1,
    )


LABEL_THRESHOLD = 20


def build_figure(points: list, routes: dict | None = None) -> go.Figure:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    fig = go.Figure()
    fig.add_trace(_background_trace())

    routes = routes or {}
    for algo, path in routes.items():
        if len(path) < 2 or any(i < 0 or i >= len(points) for i in path):
            continue  # too short, or a stale route left over from a previous point set
        route_x = [points[i][0] for i in path] + [points[path[0]][0]]
        route_y = [points[i][1] for i in path] + [points[path[0]][1]]
        fig.add_trace(go.Scatter(
            x=route_x, y=route_y, mode="lines",
            line=dict(color=ROUTE_COLORS.get(algo, "#000"), width=2),
            name=ALGO_LABELS.get(algo, algo),
            hoverinfo="skip",
        ))

    show_labels = len(points) <= LABEL_THRESHOLD
    fig.add_trace(go.Scatter(
        x=xs, y=ys,
        mode="markers+text" if show_labels else "markers",
        marker=dict(size=14, color="#2563eb"),
        text=[str(i) for i in range(len(points))] if show_labels else None,
        textposition="top center",
        textfont=dict(size=9),
        hoverinfo="text",
        hovertext=[f"Точка {i}: ({p[0]:.0f}, {p[1]:.0f})" for i, p in enumerate(points)],
        showlegend=False,
    ))
    fig.update_layout(
        xaxis=dict(range=CANVAS_X_RANGE, zeroline=False, showgrid=False, title="X"),
        yaxis=dict(range=CANVAS_Y_RANGE, zeroline=False, showgrid=False, title="Y", scaleanchor="x"),
        margin=dict(l=40, r=20, t=20, b=40),
        clickmode="event",
        showlegend=bool(routes),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        plot_bgcolor=BG_COLOR,
    )
    return fig


def build_routes_figure(points: list, results: dict) -> go.Figure:
    """Отдельная панель на каждый алгоритм — совпадающие маршруты больше не перекрывают друг друга."""
    results = results or {}
    algos = results.get("algorithms", {})
    algo_keys = [k for k in ("exact", "sa", "ga") if k in algos]

    if not algo_keys or len(points) < 2:
        fig = go.Figure()
        fig.add_annotation(text="Запусти алгоритмы, чтобы увидеть маршруты",
                            showarrow=False, font=dict(color="gray"))
        fig.update_layout(
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            plot_bgcolor=BG_COLOR, height=260, margin=dict(l=20, r=20, t=20, b=20),
        )
        return fig

    fig = make_subplots(
        rows=1, cols=len(algo_keys),
        subplot_titles=[f"{ALGO_LABELS[k]} — {algos[k]['length']:.0f}" for k in algo_keys],
    )

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    ROUTE_PANEL_LABEL_THRESHOLD = 15
    show_labels = len(points) <= ROUTE_PANEL_LABEL_THRESHOLD

    for i, key in enumerate(algo_keys, start=1):
        path = algos[key]["path"]
        valid_route = len(path) >= 2 and all(0 <= j < len(points) for j in path)
        if valid_route:
            route_x = [points[j][0] for j in path] + [points[path[0]][0]]
            route_y = [points[j][1] for j in path] + [points[path[0]][1]]
            fig.add_trace(
                go.Scatter(x=route_x, y=route_y, mode="lines",
                           line=dict(color=ROUTE_COLORS.get(key, "#000"), width=2),
                           hoverinfo="skip", showlegend=False),
                row=1, col=i,
            )
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys,
                mode="markers+text" if show_labels else "markers",
                marker=dict(size=7, color="#2563eb"),
                text=[str(j) for j in range(len(points))] if show_labels else None,
                textposition="top center", textfont=dict(size=7),
                hoverinfo="text",
                hovertext=[f"Точка {j}" for j in range(len(points))],
                showlegend=False,
            ),
            row=1, col=i,
        )

    fig.update_xaxes(range=CANVAS_X_RANGE, showgrid=False, zeroline=False, showticklabels=False)
    fig.update_yaxes(range=CANVAS_Y_RANGE, showgrid=False, zeroline=False, showticklabels=False)
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor=BG_COLOR)
    return fig


def build_results_table(results: dict):
    results = results or {}
    algos = results.get("algorithms", {})
    if not algos:
        return html.Div("Пока нет результатов — нажми «Запустить».", style={"color": "gray"})

    best_len_displayed = min(round(r["length"], 1) for r in algos.values())
    header = html.Tr([
        html.Th("Алгоритм", style=CELL_STYLE),
        html.Th("Длина", style=CELL_STYLE),
        html.Th("Время, с", style=CELL_STYLE),
    ])
    rows = [header]
    for key, r in algos.items():
        is_best = round(r["length"], 1) == best_len_displayed
        cell_style = dict(CELL_STYLE, fontWeight=("bold" if is_best else "normal"))
        time_val = r.get("time_seconds")
        time_display = f"{time_val:.3f}" if time_val is not None else "—"
        rows.append(html.Tr([
            html.Td(ALGO_LABELS.get(key, key), style=cell_style),
            html.Td(f"{r['length']:.1f}", style=cell_style),
            html.Td(time_display, style=cell_style),
        ]))
    return html.Table(rows, style={"borderCollapse": "collapse", "marginTop": "8px"})


def build_convergence_figure(results: dict) -> go.Figure:
    results = results or {}
    algos = results.get("algorithms", {})
    fig = go.Figure()
    has_history = False
    for key in ("sa", "ga"):
        if key in algos and "history" in algos[key]:
            has_history = True
            fig.add_trace(go.Scatter(
                y=algos[key]["history"], mode="lines",
                name=ALGO_LABELS.get(key, key),
                line=dict(color=ROUTE_COLORS.get(key, "#000")),
            ))
    fig.update_layout(
        margin=dict(l=40, r=20, t=20, b=40),
        xaxis_title="Итерация / поколение",
        yaxis_title="Длина маршрута",
        showlegend=has_history,
        plot_bgcolor=BG_COLOR,
    )
    if not has_history:
        fig.add_annotation(
            text="График появится после запуска SA или ГА",
            showarrow=False, font=dict(color="gray"),
        )
    return fig


TOGGLE_ON_STYLE = {
    "width": "100%", "marginBottom": "8px", "padding": "8px",
    "backgroundColor": "#16a34a", "color": "white", "border": "none",
    "forcedColorAdjust": "none",
}
TOGGLE_OFF_STYLE = {
    "width": "100%", "marginBottom": "8px", "padding": "8px",
    "backgroundColor": "#e5e7eb", "color": "#111827", "border": "none",
    "forcedColorAdjust": "none",
}

app.layout = html.Div([
    html.H2("Оптимизатор логистики — визуализация TSP"),
    html.P(
        "Кликай по полю справа — каждый клик добавляет точку (город). "
        "Выбери алгоритмы слева и нажми «Запустить».",
        style={"color": "#374151", "marginTop": "-8px"},
    ),

    html.Div([
        html.Div([
            html.Button(
                "Режим добавления точек: ВКЛ",
                id="toggle-add-mode", n_clicks=0,
                style=TOGGLE_ON_STYLE,
            ),
            html.Button(
                "Очистить",
                id="clear-button", n_clicks=0,
                style={"width": "100%", "marginBottom": "16px", "padding": "8px"},
            ),

            html.Label("Алгоритмы:"),
            dcc.Checklist(
                id="algo-checklist",
                options=[
                    {"label": " Точный (Held-Karp, N≤13)", "value": "exact"},
                    {"label": " Имитация отжига", "value": "sa"},
                    {"label": " Генетический алгоритм", "value": "ga"},
                ],
                value=["sa"],
                style={"marginBottom": "16px"},
            ),

            html.Button(
                "Запустить",
                id="run-button", n_clicks=0, disabled=True,
                style={"width": "100%", "padding": "8px"},
            ),
            html.Div(id="run-status", style={"fontSize": "0.9em", "color": "#6b7280", "marginTop": "6px"}),

            html.Hr(),
            html.Div(id="point-count", children="Точек: 0"),
        ], style={
            "width": "260px", "padding": "16px", "verticalAlign": "top",
            "display": "inline-block", "boxSizing": "border-box",
        }),

        html.Div([
            dcc.Loading(
                dcc.Graph(id="main-graph", config={"displayModeBar": False},
                          style={"height": "520px"}),
            ),
        ], style={
            "width": "760px", "display": "inline-block", "verticalAlign": "top",
        }),
    ]),

    html.Div([
        html.H4("Маршруты по алгоритмам"),
        dcc.Loading(dcc.Graph(id="routes-graph", config={"displayModeBar": False})),
    ], style={"marginTop": "16px"}),

    html.Div([
        html.Div([
            html.H4("Результаты"),
            dcc.Loading(html.Div(id="results-table")),
        ], style={"width": "48%", "display": "inline-block", "verticalAlign": "top"}),

        html.Div([
            html.H4("Сходимость"),
            dcc.Loading(
                dcc.Graph(id="convergence-graph", config={"displayModeBar": False},
                          style={"height": "260px"}),
            ),
        ], style={"width": "48%", "display": "inline-block", "verticalAlign": "top", "marginLeft": "4%"}),
    ], style={"marginTop": "24px"}),

    dcc.Store(id="points-store", data=[]),
    dcc.Store(id="add-mode-store", data=True),
    dcc.Store(id="results-store", data={"algorithms": {}, "warnings": []}),
])


@app.callback(
    Output("add-mode-store", "data"),
    Output("toggle-add-mode", "children"),
    Output("toggle-add-mode", "style"),
    Input("toggle-add-mode", "n_clicks"),
    State("add-mode-store", "data"),
    prevent_initial_call=True,
)
def toggle_add_mode(n_clicks, current_mode):
    new_mode = not current_mode
    if new_mode:
        return new_mode, "Режим добавления точек: ВКЛ", TOGGLE_ON_STYLE
    return new_mode, "Режим добавления точек: ВЫКЛ", TOGGLE_OFF_STYLE


@app.callback(
    Output("points-store", "data"),
    Input("main-graph", "clickData"),
    Input("clear-button", "n_clicks"),
    State("points-store", "data"),
    State("add-mode-store", "data"),
    prevent_initial_call=True,
)
def update_points(click_data, clear_clicks, points, add_mode):
    triggered = ctx.triggered_id
    if triggered == "clear-button":
        return []
    if triggered == "main-graph" and add_mode:
        return add_point(points, click_data)
    return points


@app.callback(
    Output("results-store", "data"),
    Input("points-store", "data"),
    prevent_initial_call=True,
)
def reset_results_on_points_change(points):
    return {"algorithms": {}, "warnings": []}


@app.callback(
    Output("results-store", "data", allow_duplicate=True),
    Output("run-status", "children"),
    Input("run-button", "n_clicks"),
    State("points-store", "data"),
    State("algo-checklist", "value"),
    prevent_initial_call=True,
)
def run_solvers(n_clicks, points, selected):
    if len(points) < 2:
        return {"algorithms": {}, "warnings": []}, "Нужно минимум 2 точки."
    if not selected:
        return {"algorithms": {}, "warnings": []}, "Выбери хотя бы один алгоритм."
    result = run_algorithms(points, selected)
    msg = "Готово."
    if result["warnings"]:
        msg = " ".join(result["warnings"])
    return result, msg


@app.callback(
    Output("main-graph", "figure"), Output("point-count", "children"), Output("run-button", "disabled"),
    Input("points-store", "data"),
)
def refresh_graph(points):
    n = len(points)
    return build_figure(points), f"Точек: {n}", n < 2


@app.callback(Output("routes-graph", "figure"), Input("points-store", "data"), Input("results-store", "data"))
def update_routes_graph(points, results):
    return build_routes_figure(points, results)


@app.callback(
    Output("results-table", "children"),
    Input("results-store", "data"),
)
def update_results_table(results):
    return build_results_table(results)


@app.callback(
    Output("convergence-graph", "figure"),
    Input("results-store", "data"),
)
def update_convergence_graph(results):
    return build_convergence_figure(results)


if __name__ == "__main__":
    app.run(debug=True)