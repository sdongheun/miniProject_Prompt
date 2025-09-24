from recommender import recommend
import json

if __name__ == "__main__":
    result = recommend(meal="breakfast", count=3)
    print(json.dumps(result, ensure_ascii=False, indent=2))
