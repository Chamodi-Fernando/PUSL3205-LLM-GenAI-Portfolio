# Lab 02 — LLMs in Everyday Challenges: *Sipwise* (Group 4)

| | |
|---|---|
| **Laboratory session** | Lab 02 — LLMs in Everyday Life: designing a product with an LLM |
| **Module** | PUSL3205 Large Language Models and Generative AI |
| **Student** | ICKS Fernando |
| **Date** | 3 October 2026 |
| **Type** | Group activity (Group 4): product design and presentation, no notebook |
| **Group activity** | [members](group-activity/group-members.md) · [outcomes](group-activity/activity-outcomes.md) · [discussion](group-activity/discussion-summary.md) · [slides](group-activity/sipwise-group4.pdf) |

---

## 1. Objective

This lab asked us to use a Large Language Model (LLM) as a product-development partner for an everyday student problem. Each group received a different challenge. They had to produce a product concept, a name, key features, a target user and a visual prototype or mock-up, then present it in 2–3 minutes.

Our group (Group 4) was given **"The Dehydrated Student"**. Students spend hours in lectures, labs and study sessions and often drink only once they feel thirsty. The task was to design a product that helps students keep a better drinking habit through the day. The aim of the lab was less about building a working product and more about practising how to *apply* an LLM to a real situation, and thinking critically about the result.

## 2. Tasks and Implementation

The group used **Claude** (Anthropic's LLM) as the development partner. The work was done quickly in a single session rather than as a planned, multi-step process. One group member described the challenge to Claude and used it to generate the whole concept and the slide deck. This covered the problem framing, the product name, the features, the target user, the screen mock-ups and the diagrams. The group then reviewed the slides and split them into parts, and each member presented one part in the final presentation.

## 3. Results and Evidence — the Sipwise product

**Name and tagline.** *Sipwise* — "drink water on your class schedule, not when you're already thirsty."

**Problem identified.** The slides break the problem into three parts:
- Students go hours without drinking during back-to-back sessions.
- Thirst is a late signal, so drinking only when thirsty means already being behind.
- Generic hourly reminder apps buzz in the middle of lectures, so students mute them.

**Target user.** University students on packed timetables who already carry a bottle but forget to drink from it. The key insight was that the missing piece is not the bottle but *a reminder at the right moment*. Typical situations are long lecture blocks, labs where bottles stay in bags, and exam-season study nights.

**Product concept.** A phone app and a smart bottle cap that work together.

| Component | What it does |
|---|---|
| Timetable-aware app | Plans drinks around the class timetable and sends reminders only at breaks, never mid-lecture |
| Smart cap (ESP32) | Counts each bottle opening as a sip, glows amber when the user falls behind, and warns the phone if the bottle is left behind (Bluetooth proximity) |
| AI timetable import | The user uploads a photo or PDF of their timetable and the drinking plan is built automatically |

![Figure 1](screenshots/app-today-and-nudges.png)
*Figure 1 — App mock-up: daily progress ring, a goal that rises on hot days, one-tap manual logging, a sip plan from the timetable, and lock-screen reminders including a "left your bottle?" alert.*

![Figure 2](screenshots/refill-map-and-streaks.png)
*Figure 2 — Campus refill map showing the nearest water point, and a friends' streak leaderboard for light social motivation.*

![Figure 3](screenshots/smart-cap.png)
*Figure 3 — The smart cap: a blue pulse after each sip when on track, and an amber glow when falling behind. In class it glows instead of buzzing the phone.*

**How a reminder is decided.** The app combines three inputs: the class timetable, the sip count from the cap, and the day's heat. If the student is not behind target, it stays quiet. If they are behind and in a lecture, only the cap glows, and a proper notification waits until the next break. If they are not in class, an AI-written reminder is sent straight away (Figure 4).

![Figure 4](screenshots/nudge-decision-flow.png)
*Figure 4 — Decision flow for when and how the product reminds the user.*

**Where the LLM sits inside the product.** As well as being used to *design* Sipwise, an LLM is also part of the product itself. It has three jobs (Figure 5):
1. Reading a timetable photo or PDF and extracting classes and break times.
2. Writing personalised reminders that mention the next class or a friend's streak, and understanding plain-language changes such as "my Thursday lab moved to 3pm".
3. Turning a manual entry such as "had a Milo at the canteen" into a logged drink with an estimated amount.

![Figure 5](screenshots/llm-three-jobs.png)
*Figure 5 — The three jobs the LLM performs inside Sipwise.*

## 4. Observations

**What worked well.** The concept answers the lab brief clearly. It has a name, a defined user, eight features and a full set of mock-ups and diagrams. Its strongest idea is *timing*: tying reminders to class breaks directly fixes the reason students ignore normal reminder apps. The amber glow is also a sensible, quiet way to remind someone during a lecture. Using an LLM for timetable reading and plain-language input is a good fit, because these tasks deal with messy, unstructured information that fixed rules handle badly.

**Limitations and critical points.**
- **Sip counting is an estimate.** The cap counts *openings*, not millilitres. One opening could be a small sip or half the bottle, so the progress numbers are approximate. A weight or flow sensor would be more accurate but more costly.
- **LLM errors.** Timetable parsing and drink estimation can be wrong, for example by misreading a scanned table or misjudging the size of a drink. The app would need a simple way for users to check and correct what the LLM produced.
- **Privacy.** The product uses timetables, location (the refill map and left-behind alerts) and friends' data. Sending this to an LLM service needs clear consent and careful data handling.
- **Feasibility not tested.** No user research or hardware testing was done. Hydration targets (for example 2.6 L) were shown as examples only and should come from health guidance, not the LLM.

**About the process.** Claude produced a complete, polished concept very quickly, which shows how useful LLMs are for early idea generation and presentation material. However, because most of the work came from one generation step, the group did less of its own critical thinking, comparing ideas or refining the design than a longer, back-and-forth process would have involved. The polish of the output can make an idea look more finished and tested than it really is.

## 5. Learning Outcomes

### Summary

Group 4 used Claude to design **Sipwise**, a timetable-aware hydration app paired with an ESP32 smart cap. It reminds students to drink at class breaks instead of mid-lecture, warns them if they leave their bottle behind, and uses an LLM to read timetables, write personalised reminders and log drinks from plain language. The concept met all of the lab's required outputs and was presented by the group in parts. The main open questions are how accurate the sip tracking is, how reliable the LLM's outputs are, and how user data is protected.

### What I learned

This lab showed me how fast an LLM can turn a short problem description into a full product concept with slides and mock-ups, something that would normally take a team much longer. It also showed me the limits of working that way. Because we accepted the first generated result, we did not really test whether the ideas were the best ones. When writing this report, I noticed weaknesses we had not discussed, such as sip counting by openings.

Two things I would do differently next time:
1. **Keep the conversation.** Saving the prompts and responses would let me show *how* the LLM was used, which was the real point of the lab.
2. **Use the LLM iteratively.** Ask it for several alternative ideas, ask it to criticise its own design, and refine the result step by step instead of relying on a single generation.

## References

- Group 4 (2026). *Sipwise — Group 4 Pitch* [slides]. Available in this folder: `group-activity/sipwise-group4.pdf`.
- Anthropic. *Claude* [Large Language Model]. https://claude.ai (used to generate the concept and slides).
