"""
Model Context Protocol (MCP) Server for ClaimGuard AI.
Exposes internal order verification, warranty checking, and policy retrieval tools
using the official MCP Python SDK (mcp 2.x MCPServer with v1 FastMCP compatibility).

Fulfills the course requirement:
"Provide an MCP server with at least two working tools and demonstrate it with a client."
"""

import sys
import contextlib

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

from src.tools import lookup_order, check_warranty_coverage, search_company_policy, evaluate_eligibility

# Initialize MCP Server
mcp_server = FastMCP(
    "ClaimGuard AI - Customer Claims Intelligence Server"
)


@mcp_server.tool()
def verify_customer_order(order_id: str) -> str:
    """
    Look up customer order details from the internal ERP database.
    Returns customer info, purchase date, carrier delivery date, tracking number, and carrier proof.
    """
    return lookup_order.invoke({"order_id": order_id})


@mcp_server.tool()
def check_device_warranty(order_id: str) -> str:
    """
    Verify manufacturer warranty and Geek Squad Protection coverage for a given order.
    """
    return check_warranty_coverage.invoke({"order_id": order_id})


@mcp_server.tool()
def search_retail_policies(query: str) -> str:
    """
    Search official return, refund, warranty, and shipping policies with exact citations and page numbers.
    """
    # Reserve stdout for JSON-RPC messages.
    with contextlib.redirect_stdout(sys.stderr):
        return search_company_policy.invoke({"query": query})


@mcp_server.tool()
def assess_return_eligibility(
    delivery_date: str,
    product_category: str,
    is_opened: bool = True,
    is_total_member: bool = False
) -> str:
    """
    Calculate return admissibility based on delivery date, product type, packaging condition, and member tier.
    """
    return evaluate_eligibility.invoke({
        "delivery_date": delivery_date,
        "product_category_or_name": product_category,
        "is_opened": is_opened,
        "is_total_member": is_total_member
    })


def run_mcp_client_demo():
    from demo_mcp_client import main
    import asyncio
    asyncio.run(main())


if __name__ == "__main__":
    if "--serve" in sys.argv:
        mcp_server.run()
    else:
        run_mcp_client_demo()
