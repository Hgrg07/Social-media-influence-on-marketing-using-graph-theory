#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[1]:


import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset from the JSON file
with open("insta_dataset1.json", "r") as file:
    data = json.load(file)

# Convert the dataset into a DataFrame
df = pd.DataFrame(data)

# Manually assign categories and subcategories to influencers
category_mapping = {
    "kathmanduuniversity": {"category": "education", "subcategories": ["masters", "bachelors", "crash course", "online"]},
    "nonextquestion": {"category": "news", "subcategories": ["sports", "national", "politics", "international"]},
    "byjus_app": {"category": "education", "subcategories": ["online", "crash course"]},
    "jd_outfits_": {"category": "fashion", "subcategories": ["jeans", "skirt", "one piece", "crop top"]},
    "myapplecase.nep": {"category": "tech", "subcategories": ["cases"]},
    "nepal.food": {"category": "food", "subcategories": ["homemade", "organic", "chinese", "fastfood"]},
    "thegirlsselect": {"category": "tech", "subcategories": ["accessories", "home appliances"]},
    "everythingaboutnepal": {"category": "news", "subcategories": ["sports", "nature", "culture"]},
    "laviz_gadgets": {"category": "tech", "subcategories": ["accessories", "home appliances"]},
    "wtwnepal": {"category": "fashion", "subcategories": ["one piece", "crop top", "skirt", "jeans"]},
    "mydarlingfood": {"category": "food", "subcategories": ["fastfood", "chinese", "homemade", "organic"]},
    "caseholic.nepal": {"category": "tech", "subcategories": ["cases"]},
    "palmonas_official": {"category": "fashion", "subcategories": ["accessories"]},
    "routineofnepalbanda": {"category": "news", "subcategories": ["politics", "national", "international", "sports"]}
}

# Add the 'category' and 'subcategories' columns to the DataFrame
df["category"] = df["userName"].map(lambda x: category_mapping[x]["category"])
df["subcategories"] = df["userName"].map(lambda x: category_mapping[x]["subcategories"])

# Build a graph of influencers
G = nx.Graph()

# Add nodes (influencers) with their attributes
for index, row in df.iterrows():
    G.add_node(row["userName"], followers=row["followersCount"], category=row["category"], subcategories=row["subcategories"])

# Add edges (relationships between influencers)
# For simplicity, assume influencers in the same category are connected
for index1, row1 in df.iterrows():
    for index2, row2 in df.iterrows():
        if index1 != index2 and row1["category"] == row2["category"]:
            G.add_edge(row1["userName"], row2["userName"])

# Function to recommend influencers based on category and subcategories
def recommend_influencers(graph, product_category, product_subcategories, top_n=5):
    # Filter nodes by category and subcategories
    category_nodes = [node for node, attr in graph.nodes(data=True) if attr["category"] == product_category]
    subcategory_nodes = [node for node in category_nodes if any(sub in graph.nodes[node]["subcategories"] for sub in product_subcategories)]

    if not subcategory_nodes:
        return f"No influencers found in the category '{product_category}' with subcategories {product_subcategories}"

    # Create a subgraph for the filtered nodes
    subgraph = graph.subgraph(subcategory_nodes)

    # Compute centrality measures
    degree_centrality = nx.degree_centrality(subgraph)
    betweenness_centrality = nx.betweenness_centrality(subgraph)
    eigenvector_centrality = nx.eigenvector_centrality(subgraph, max_iter=1000)

    # Combine centrality scores into a DataFrame
    centrality_df = pd.DataFrame({
        "userName": list(degree_centrality.keys()),
        "degree_centrality": list(degree_centrality.values()),
        "betweenness_centrality": list(betweenness_centrality.values()),
        "eigenvector_centrality": list(eigenvector_centrality.values()),
        "followers": [graph.nodes[node]["followers"] for node in degree_centrality.keys()],
        "subcategories": [graph.nodes[node]["subcategories"] for node in degree_centrality.keys()]
    })

    # Calculate a weighted score (customizable)
    centrality_df["weighted_score"] = (
        0.4 * centrality_df["degree_centrality"] +
        0.3 * centrality_df["eigenvector_centrality"] +
        0.2 * centrality_df["betweenness_centrality"] +
        0.1 * (centrality_df["followers"] / centrality_df["followers"].max())
    )

    # Prioritize influencers based on the rank of the specified subcategory
    for subcategory in product_subcategories:
        centrality_df["weighted_score"] += centrality_df["subcategories"].apply(lambda subs: 1 if subcategory in subs else 0)

    # Sort by weighted score and return top influencers
    top_influencers = centrality_df.sort_values(by="weighted_score", ascending=False).head(top_n)
    return top_influencers

# Function to plot the relationship between product and influencers
def plot_influencer_network(graph, product_name, product_category, product_subcategories):
    # Filter nodes by category and subcategories
    category_nodes = [node for node, attr in graph.nodes(data=True) if attr["category"] == product_category]
    subcategory_nodes = [node for node in category_nodes if any(sub in graph.nodes[node]["subcategories"] for sub in product_subcategories)]

    if not subcategory_nodes:
        print(f"No influencers found in the category '{product_category}' with subcategories {product_subcategories}")
        return

    # Create a subgraph for the filtered nodes
    subgraph = graph.subgraph(subcategory_nodes)

    # Plot the network graph
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(subgraph)
    nx.draw(subgraph, pos, with_labels=True, node_size=3000, node_color="lightblue", font_size=10, font_weight="bold", edge_color="gray")
    plt.title(f"Influencer Network for '{product_name}' in '{product_category}' (Subcategories: {product_subcategories})")
    plt.show()

# Function to plot influencer analysis
def plot_influencer_analysis(df, product_name, category):
    # Filter influencers by category
    category_influencers = df[df["category"] == category]

    if category_influencers.empty:
        print(f"No influencers found in the category: {category}")
        return

    # Plot 1: Bar plot of top influencers by follower count
    plt.figure(figsize=(10, 6))
    sns.barplot(data=category_influencers, x="followersCount", y="userName", palette="viridis")
    plt.title(f"Top Influencers in '{category}' Category for Promoting '{product_name}'")
    plt.xlabel("Followers Count")
    plt.ylabel("Influencer Username")
    plt.show()

    # Plot 2: Pie chart of influencer distribution by follower count
    plt.figure(figsize=(8, 8))
    category_influencers["followersCount"].plot.pie(
        labels=category_influencers["userName"],
        autopct="%1.1f%%",
        startangle=90,
        colors=sns.color_palette("viridis", len(category_influencers)),
    )
    plt.title(f"Influencer Distribution for '{product_name}' in '{category}' Category")
    plt.ylabel("")
    plt.show()

# Function to plot the original graph
def plot_original_graph(graph):
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(graph)
    nx.draw(graph, pos, with_labels=True, node_size=3000, node_color="lightblue", font_size=10, font_weight="bold", edge_color="gray")
    plt.title("Original Influencer Network Graph")
    plt.show()

# Main program
if __name__ == "__main__":
    # Ask the user for product name, category, and subcategories
    product_name = input("Enter the name of your product: ")
    product_category = input("Enter the category of your product (e.g., food, fashion, tech): ").strip().lower()
    product_subcategories = input("Enter the subcategories (comma-separated, e.g., organic, homemade): ").strip().lower().split(",")

    # Recommend influencers
    top_influencers = recommend_influencers(G, product_category, product_subcategories)
    print(f"\nTop Influencers for '{product_name}' in '{product_category}' (Subcategories: {product_subcategories}):")
    print(top_influencers[["userName", "weighted_score", "followers", "subcategories"]])

    # Plot the influencer network
    plot_influencer_network(G, product_name, product_category, product_subcategories)

    # Plot influencer analysis
    plot_influencer_analysis(df, product_name, product_category)


# In[ ]:




