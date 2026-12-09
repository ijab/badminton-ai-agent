"""mcp_server.py: expose the badminton tools over MCP, so any MCP client can call them."""
import contextlib
import json
import os
import sys

# Claude Desktop starts this script from another folder; relative paths
# (embeddings.json, rackets.json, .env) must resolve next to this file.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from mcp.server.mcpserver import MCPServer
from badminton_recommend_racket import recommend_racket as recommend_racket_json
from semantic_search_tool import semantic_search

mcp = MCPServer("badminton")


@mcp.tool()
def search_knowledge(query: str) -> str:
    """Search the badminton gear knowledge base (rackets, shoes, shuttles).
    Use specific keywords, such as 4U, string tension, or shuttle speed."""
    # stdio carries the protocol on stdout, so any print() inside the tool
    # would corrupt it. Send those prints to stderr instead.
    with contextlib.redirect_stdout(sys.stderr):
        return semantic_search(query)


@mcp.tool()
def recommend_racket(level: str, budget: float, style: str | None = None) -> str:
    """Recommend rackets from the catalog.
    level: beginner, intermediate, or advanced. budget: in USD.
    style: attack, defense, or balanced; leave it out if the user didn't say."""
    args = {"level": level, "budget": budget}
    if style:
        args["style"] = style
    with contextlib.redirect_stdout(sys.stderr):
        return recommend_racket_json(json.dumps(args))


if __name__ == "__main__":
    mcp.run(transport="stdio")