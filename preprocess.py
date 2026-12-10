def rating_to_sentiment(rating):
    if rating in [1, 2]:
        return 0
    elif rating == 3:
        return 1
    elif rating in [4, 5]:
        return 2
    else:
        raise ValueError("Invalid star rating")


if __name__ == "__main__":
    for rating in range(1, 6):
        print(rating, rating_to_sentiment(rating))
