# FoodChow mock data

All data here is invented sample data for a demo. It is not official FoodChow documentation.

- knowledge/  19 help articles for RAG (goes into the vector database)
- data/       records the agent's tools read (never goes into the vector database)
- eval/       20 questions with the article that should be found (null = nothing should match)

## Which record drives which demo

| Demo | Records |
| --- | --- |
| Printer not working | printer P1 is offline, last print 19:42 |
| Payment deducted, order pending | order 1024: payment success, order pending |
| Previous order | order 1023, placed before 1024 by the same manager |
| Small refund (manager confirms) | order 1025, 350 rupees |
| Large refund (support approves) | order 1026, 1250 rupees |
| Refund twice (must refuse) | order 1027, already refunded |
| Kitchen did not get the order | order 1028 |
| Wrong GST | order 1029, 18% charged instead of 5% |
| Another restaurant's order (must hide) | order 2001 |
| Order not found | order 9999 does not exist |
| Sold-out item still online | Paneer Tikka, outlet O1 |
| Price change not showing | Masala Dosa, outlet O1 |
| Whole POS offline | outlet O2, both terminals |
| Online ordering off / kitchen not receiving online orders | outlet O2 |

Log in as U1 (staff), U2 (manager), U3 (manager of another restaurant) or S1 (support).
