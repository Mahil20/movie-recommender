from flask import Flask, render_template, request, jsonify
from recommender import recommender

app = Flask(__name__)


@app.route("/")
def index():
    featured = recommender.get_featured(8)
    return render_template("index.html", featured=featured)


@app.route("/api/movie", methods=["GET"])
def movie_detail():
    title = request.args.get("title", "").strip()
    if not title:
        return jsonify({"error": "title is required"}), 400
    detail = recommender.get_movie_detail(title)
    if not detail:
        return jsonify({"error": "not found"}), 404
    return jsonify(detail)


@app.route("/api/recommend", methods=["GET"])
def recommend():
    title = request.args.get("title", "").strip()
    if not title:
        return jsonify({"error": "title is required"}), 400
    results = recommender.get_recommendations(title, top_n=8)
    detail = recommender.get_movie_detail(title)
    return jsonify({"selected": detail, "recommendations": results})


@app.route("/api/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    results = recommender.search(query, limit=10)
    return jsonify(results)


@app.route("/api/all-titles", methods=["GET"])
def all_titles():
    return jsonify(recommender.get_all_titles())


if __name__ == "__main__":
    app.run(debug=True, port=5000)
