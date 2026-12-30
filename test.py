from load_data import movies
rc = movies[movies["Genres"].apply(lambda g: isinstance(g, list) and {"Romance", "Comedy"}.issubset(g))]
print(rc.groupby("Year")["Name"].apply(list))