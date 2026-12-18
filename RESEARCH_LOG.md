# Research log

What we tried, in order: what worked, what didn't, and why we changed direction.
Each step: **idea → what we did → result → decision**.

## 1. Question and data

- **Idea:** predict flight delays early enough for an airline to act.
- **Data found:** BTS On-Time Performance (every US domestic flight, one file per month) and hourly airport weather (ASOS stations, via the Iowa Environmental Mesonet).
- **Ideas we dropped because the data isn't public:** crew schedules, maintenance logs, passenger connections, real-time gate information. These would probably help a lot, but no airline shares them.

## 2. Setting the rules: predict 1 hour before departure

- **Idea:** use everything BTS gives us.
- **Problem:** the delay-cause columns (carrier, weather, late aircraft...) are only filled after the flight lands. Using them would mean using the future.
- **Decision:** only keep information known 1 hour before departure. We tested on 2025 and trained on 2023-2024, so the test is a full year the models never saw.
- **Idea:** use weather forecasts, to predict earlier than 1 hour ahead.
- **Not feasible:** we couldn't find a free archive of past forecasts for 361 airports. We use the weather observed 1 hour before departure instead (listed as a limit).

## 3. Cleaning problems we hit

- Weather is in UTC, flights are in local time → we converted each departure to UTC with the airport's time zone.
- A few weather sensors gave impossible values (wind over 100 knots) → capped.
- No weather station found for Palm Beach (PBI) → its weather stays missing.
- Cancelled and diverted flights (about 2%) have no arrival time → removed, "late or not" doesn't exist for them.
- Downloading and cleaning takes about 1 hour → done once in scripts (`src/`), notebooks start from one clean file.

## 4. All airlines → JetBlue only

- **Idea:** model all 20.9M flights.
- **Problem:** gradient boosting and grid search would take hours on our laptops.
- **Decision:** focus on JetBlue (730k flights): one of the most delayed US airlines, New York's airline, and small enough to use all flights without sampling. Airport-level features (traffic, recent delays) are still computed with all airlines, since a busy airport slows everyone.

## 5. Building the features, one at a time

We added groups of features and checked the 2025 AUC each time (XGBoost, `airline_benchmarking.ipynb`, section 9):

| Features | AUC 2025 | Kept? |
|---|---|---|
| Schedule and route only | 0.653 | baseline |
| + planned traffic at the airport | 0.654 | barely helps |
| + weather at both airports | 0.684 | yes |
| + recent delays at both airports | 0.733 | yes |
| + leg of the day (1st, 2nd... flight of the plane) | 0.734 | barely helps |
| + previous flight of the same plane late or not | 0.787 | yes, biggest gain |

- **Hypothesis that failed:** we expected airport traffic to matter a lot. It adds almost nothing once we know the hour and the route.
- **Hypothesis confirmed:** delays snowball. The previous flight of the same plane is the strongest signal (75% late vs 19%).
- **Caveat we found:** the previous flight's status must be known 1 hour before departure. If it lands just before, we wouldn't know yet (listed as a limit).

## 6. Checking the evening effect isn't just the route mix

- **Hypothesis:** evening flights look later (39% vs 18% in the morning) only because different routes fly at night.
- **Test:** compare morning and evening on the same 300 routes, with the same weight per route.
- **Result:** the gap stays at about +20 points. Delays really pile up during the day.

## 7. Models

- **Accuracy was misleading:** 72% of flights are on time, so saying "on time" every time already gets 72%. We used AUC instead, which measures how well the model ranks risky flights first.
- **Gradient boosting was too slow** on 500k flights → grid search on 50k flights, then trained on 200k.
- **Results on 2025:** decision tree 0.751, logistic regression 0.774, gradient boosting 0.782, random forest 0.782, XGBoost 0.785.
- **Decision:** XGBoost. But all models are close, so the features matter more than the model.

## 8. Can tuning or a stronger model do better?

| Test | Result | Decision |
|---|---|---|
| Grid search (train 2023, validate 2024) | XGBoost 0.785 → 0.787 | small gain, not worth the complexity |
| Time-based cross-validation (4 quarters of 2024) | AUC stable from 0.784 to 0.796 | no overfitting, model is stable over time |
| AutoGluon (automatic ML, `victor` branch) | 0.790 | +0.005 for 10 to 30 min of training and a black box → kept as a check only |

Going from schedule-only to our features gave +0.13 AUC. Going from XGBoost to AutoGluon gave +0.005.

## 9. From a score to a decision

- **Problem:** a 50% probability threshold means nothing for JetBlue's operations.
- **What we did:** rank 2025 flights by risk and split them into 10 groups.
- **Result:** the riskiest 10% are 78% late (vs 26% on average), about 62 flights a day, and contain 30% of all delays.
- **Open question:** the best number of flights to flag depends on JetBlue's costs (a missed delay vs a false alarm), which we don't know.
- **Idea we dropped:** a live demo on real-time flights. It needs live data feeds we don't have, so we replayed a real past evening (Aug 17, 2025) instead.

## 10. After the showcase: JetBlue vs other airlines

- **Idea (from the showcase feedback):** compare JetBlue with legacy airlines (Delta, American, United) and low-cost ones (Southwest, Spirit, Frontier, Allegiant).
- **Result:** on the same routes and time windows, JetBlue is as late as low-cost airlines (28.0% vs 28.7%) but worse than legacy ones (21.9%).
- **New finding:** JetBlue recovers less often from a late departure (17.4% of late departures still land on time, vs 22.6% for low-cost airlines), and has more than twice the carrier-caused delay minutes per flight.
- **New recommendation:** besides flagging risky flights, look at turnaround times and schedule buffers so delays stop spreading during the day.

## 11. How we used AI

We discussed our hypotheses with an AI assistant to check what was feasible with our data before coding (for example: which columns would leak future information, whether weather forecasts were available, how to compare airlines fairly). It helped us drop dead ends early. All analysis choices and results were checked and run by us.

## Limits and what we'd do next

- No internal JetBlue data (crews, maintenance) → would likely be the biggest improvement.
- Observed weather, not forecasts → with forecasts, we could predict earlier.
- Previous flight's status not always known 1 hour before.
- Same method could be applied to any airline.
