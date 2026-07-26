import dash
from dash import Dash, dcc, html, Input, Output, State, ctx
import plotly.graph_objects as go

MAX_EXACT_N = 13
CANVAS_X_RANGE = [0, 800]
CANVAS_Y_RANGE = [0, 500]

app = Dash(__name__)


def add_point(points: list, click_data: dict) -> list:
    """Extract (x, y) from a Plotly clickData event and append to the points list."""
    if not click_data:
        return points
    p = click_data["points"][0]
    return points + [[p["x"], p["y"]]]


def build_figure(points: list) -> go.Figure:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text",
        marker=dict(size=14, color="#2563eb"),
        text=[str(i) for i in range(len(points))],
        textposition="top center",
        hoverinfo="text",
        hovertext=[f"Точка {i}: ({p[0]:.0f}, {p[1]:.0f})" for i, p in enumerate(points)],
    ))
    fig.update_layout(
        xaxis=dict(range=CANVAS_X_RANGE, zeroline=False, showgrid=True, title="X"),
        yaxis=dict(range=CANVAS_Y_RANGE, zeroline=False, showgrid=True, title="Y", scaleanchor="x"),
        margin=dict(l=40, r=20, t=20, b=40),
        clickmode="event",
        showlegend=False,
        plot_bgcolor="#f8fafc",
    )
    return fig


app.layout = html.Div([
    html.H2("Оптимизатор логистики — визуализация TSP"),

    html.Div([
        html.Div([
            html.Button(
                "Режим добавления точек: ВКЛ",
                id="toggle-add-mode", n_clicks=0,
                style={"width": "100%", "marginBottom": "8px", "padding": "8px"},
            ),
            html.Button(
                "Очистить",
                id="clear-button", n_clicks=0,
                style={"width": "100%", "marginBottom": "16px", "padding": "8px"},
            ),

            html.Label("Алгоритмы (пока не подключены):"),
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
                "Запустить (появится на след. шаге)",
                id="run-button", n_clicks=0, disabled=True,
                style={"width": "100%", "padding": "8px"},
            ),

            html.Hr(),
            html.Div(id="point-count", children="Точек: 0"),
        ], style={
            "width": "260px", "padding": "16px", "verticalAlign": "top",
            "display": "inline-block", "boxSizing": "border-box",
        }),

        html.Div([
            dcc.Graph(id="main-graph", config={"displayModeBar": False},
                      style={"height": "520px"}),
        ], style={
            "width": "760px", "display": "inline-block", "verticalAlign": "top",
        }),
    ]),

    dcc.Store(id="points-store", data=[]),
    dcc.Store(id="add-mode-store", data=True),
])


@app.callback(
    Output("add-mode-store", "data"),
    Output("toggle-add-mode", "children"),
    Input("toggle-add-mode", "n_clicks"),
    State("add-mode-store", "data"),
    prevent_initial_call=True,
)
def toggle_add_mode(n_clicks, current_mode):
    new_mode = not current_mode
    label = "Режим добавления точек: ВКЛ" if new_mode else "Режим добавления точек: ВЫКЛ"
    return new_mode, label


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
    Output("main-graph", "figure"),
    Output("point-count", "children"),
    Output("run-button", "disabled"),
    Input("points-store", "data"),
)
def refresh_graph(points):
    n = len(points)
    return build_figure(points), f"Точек: {n}", n < 2


if __name__ == "__main__":
    app.run(debug=True)
