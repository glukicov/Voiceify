---
link: https://example.org/posts/slow-query
title: The report took nine minutes, so I made tea
---
For months our club's membership report took nine minutes to run, and for months I treated that as a tea break rather than a problem.

Last weekend I finally timed each step. Loading the members took 2 seconds. Loading their payments took 8 minutes and 50 seconds, because I was asking the database for one person at a time, very politely, about three thousand times.

I asked for everybody at once instead. The report now takes 4 seconds, which is great news for the club and terrible news for my tea consumption.

I did check the totals against the old version before deleting it. They matched, apart from one member who had paid twice. Sorry, Joan.
