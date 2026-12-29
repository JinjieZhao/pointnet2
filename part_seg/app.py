from flask import Flask, request

from .clouds import REST_PORT, parser
from .evaluate_part import from_args


def create_app(predict):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

    @app.route("/point", methods=["POST", "GET"])
    def point():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("ndarray"), list):
            return {"error": "Expected JSON with an ndarray array"}, 400
        try:
            labels = predict(body["ndarray"])
        except (TypeError, ValueError, OverflowError):
            return {"error": "Invalid point cloud"}, 400
        return {"ndarray": labels.tolist()}

    return app


if __name__ == "__main__":
    args = parser(REST_PORT, model=True).parse_args()
    with from_args(args) as predict:
        create_app(predict).run(host=args.host, port=args.port, debug=False)
