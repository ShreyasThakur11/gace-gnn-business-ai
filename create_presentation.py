"""
Generates a 10-slide executive PowerPoint presentation (.pptx) explaining:
- Ma et al. (2025): Customer Engagement Prediction on Social Media: A Graph Neural Network Method (GACE)
- How Graph Neural Networks work
- Why GNNs are used in business
- How to use GACE step-by-step
- Why GACE is better than traditional models (MLP, LogReg, DeepWalk, HAN, MAGNN)
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# Color Palette (Corporate Navy + Slate + Amber/Emerald accents)
NAVY = RGBColor(15, 23, 42)        # #0F172A
BLUE = RGBColor(37, 99, 235)       # #2563EB
TEAL = RGBColor(13, 148, 136)      # #0D9488
AMBER = RGBColor(217, 119, 6)      # #D97706
SLATE = RGBColor(71, 85, 105)      # #475569
LIGHT_BG = RGBColor(248, 250, 252) # #F8FAFC
CARD_BG = RGBColor(241, 245, 249)  # #F1F5F9
WHITE = RGBColor(255, 255, 255)


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title_text, subtitle_text=None):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    tx = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(12.1), Inches(0.75))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if subtitle_text:
        p2 = tf.add_paragraph()
        p2.text = subtitle_text
        p2.font.size = Pt(13)
        p2.font.color.rgb = SLATE


def add_card(slide, left, top, width, height, title, bullets, accent_color=BLUE):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = RGBColor(203, 213, 225)
    card.line.width = Pt(1)

    # Left accent strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.1), Inches(0.08), Inches(height - 0.2))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    tx = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.15), Inches(width - 0.35), Inches(height - 0.3))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p.space_after = Pt(6)

    for b in bullets:
        bp = tf.add_paragraph()
        bp.text = f"• {b}"
        bp.font.size = Pt(12.5)
        bp.font.color.rgb = SLATE
        bp.space_after = Pt(4)


def add_footer(slide, page_num):
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(12.1), Inches(0.3))
    tf = tx.text_frame
    p = tf.paragraphs[0]
    p.text = f"AI & ML in Business  |  GACE: Graph Neural Network for Customer Engagement (Ma et al., ISR 2025)          Slide {page_num}"
    p.font.size = Pt(9.5)
    p.font.color.rgb = RGBColor(148, 163, 184)


def build_presentation(base_dir):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    charts_dir = os.path.join(base_dir, "charts")

    # -----------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # -----------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, NAVY)

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.5), Inches(1.2), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = AMBER
    accent.line.fill.background()

    tx = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.5), Inches(3.2))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Customer Engagement Prediction on Social Media:\nA Graph Neural Network Method (GACE)"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.space_after = Pt(18)

    p2 = tf.add_paragraph()
    p2.text = "AI & ML in Business — Paper Breakdown, Architecture & Business ROI Simulation"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(147, 197, 253)
    p2.space_after = Pt(24)

    p3 = tf.add_paragraph()
    p3.text = "Source Paper: Tengteng Ma, Yuheng Hu, Yingda Lu, Siddhartha Bhattacharyya\nInformation Systems Research (Vol. 36, No. 3, Sept 2025, pp. 1887–1897)"
    p3.font.size = Pt(13)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    # -----------------------------------------------------------------------
    # SLIDE 2: Business Context & Why This Matters
    # -----------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2, LIGHT_BG)
    add_header(s2, "1. Business Context: Why Predict Social Media Engagement?",
               "Moving from guesswork to precision-targeted digital marketing")

    add_card(s2, 0.6, 1.35, 3.85, 2.3, "67% Purchase Influence", [
        "67% of consumers have bought products influenced by social media content.",
        "Effective engagement boosts brand awareness, loyalty, and profitability."
    ], BLUE)

    add_card(s2, 4.75, 1.35, 3.85, 2.3, "13% Annoyance Cost", [
        "One unsuccessful ad/engagement creates a 13% chance of consumer annoyance.",
        "False positives cause brand distrust and wasted ad spend."
    ], AMBER)

    add_card(s2, 8.9, 1.35, 3.85, 2.3, "Pre-Launch Strategy Testing", [
        "Predict likes, comments, and shares before deploying campaigns.",
        "Enables direct promotions to high-propensity users under budget limits."
    ], TEAL)

    add_card(s2, 0.6, 3.95, 12.15, 2.8, "Dataset Scale Validated in the Study (Facebook)", [
        "666,188 real customer engagements collected across 2 years (Jan 2014 – Dec 2015).",
        "91,342 active consumers (3+ engagements) interacting with 35,665 posts from 47 diverse brands.",
        "Brands span both similar & contrasting categories (e.g., sportswear vs. clothing, cars vs. cosmetics).",
        "Segmented into four 6-month Customer-Brand Networks (T1, T2, T3, T4) to capture evolving behavior."
    ], NAVY)
    add_footer(s2, 2)

    # -----------------------------------------------------------------------
    # SLIDE 3: Why Is a Graph Neural Network (GNN) Used?
    # -----------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3, LIGHT_BG)
    add_header(s3, "2. Why Use Graph Neural Networks (GNNs)?",
               "Why traditional tabular ML fails to capture social media ecosystems")

    add_card(s3, 0.6, 1.4, 5.85, 5.3, "Limitations of Traditional Models (LogReg, Trees, SVM, MLP)", [
        "Two-Step Siloed Workflow: Requires manual feature engineering & labor-intensive human labeling before modeling.",
        "Treats Users & Posts as Isolated Rows: Ignores who else liked the post, which brand owns it, and how brands relate.",
        "Static Snapshots: Struggles to model how user preferences shift over time.",
        "Result: Low recall & high false-positive rates (MLP achieves only 0.637 accuracy on this dataset)."
    ], AMBER)

    add_card(s3, 6.85, 1.4, 5.85, 5.3, "Why GNNs & Heterogeneous Networks Solve This", [
        "Natural Fit for Social Data: Social media is inherently a graph of Users, Posts, and Brands.",
        "Heterogeneous Customer-Brand Network (CBN): Captures multiple node types & edge types (binary user-post, post-brand, and weighted brand-brand links).",
        "End-to-End Representation Learning: Automatically learns latent user & post vectors without manual graph heuristics.",
        "Captures Ripple Effects: Learns from multi-hop paths (friends' likes, brand loyalty, and brand similarity)."
    ], TEAL)
    add_footer(s3, 3)

    # -----------------------------------------------------------------------
    # SLIDE 4: How Graph Neural Networks Work (GACE Architecture)
    # -----------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4, LIGHT_BG)
    add_header(s4, "3. How GNNs Work: The 5-Stage GACE Architecture",
               "From raw social media logs to real-time engagement probability")

    stages = [
        ("Stage 1: Input & Embedding", "Posts: GloVe word vectors + GPT-3.5 (6 content types) + metadata.\nBrands: Wikipedia GloVe cosine similarity.\nLinear projection to d-dim space.", BLUE),
        ("Stage 2: Temporal CBN", "Build chronological graphs {G_t1, G_t2, G_t3, G_t4} to separate past vs. recent interactions.", TEAL),
        ("Stage 3: Metapath GNN", "Aggregate neighbor info from farthest hop inward using max-pooling & weighted brand edges (Eq. 3–4).", NAVY),
        ("Stage 4: Attention & Time", "Learn user-specific metapath weights β via softmax (Eq. 5–6) + Time Decay α = (1+e^-t)^-1.", AMBER),
        ("Stage 5: MLP Prediction", "Concatenate user vector H_u & post vector H_p -> 3-layer MLP + Sigmoid -> P(engage) ∈ (0,1).", BLUE),
    ]
    x_pos = 0.55
    for title, desc, col in stages:
        add_card(s4, x_pos, 1.5, 2.32, 4.9, title, [desc], col)
        x_pos += 2.48

    add_footer(s4, 4)

    # -----------------------------------------------------------------------
    # SLIDE 5: Theory-Driven Metapaths (Core Innovation)
    # -----------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5, LIGHT_BG)
    add_header(s5, "4. How GACE Works: Three Theory-Driven Metapaths",
               "Replacing random graph walks with consumer behavior theory")

    add_card(s5, 0.6, 1.45, 3.85, 3.7, "UPUP: Similar User Factor", [
        "Path: User → Post → User → Post",
        "Theory: Sociological Homophily & Collaborative Filtering.",
        "Logic: If User 1 & User 2 both liked Post 1, and User 2 likes Post 2, User 1 is likely to engage with Post 2."
    ], BLUE)

    add_card(s5, 4.75, 1.45, 3.85, 3.7, "UPBP: Brand Loyalty Factor", [
        "Path: User → Post → Brand → Post",
        "Theory: Brand Trust & Repeat Engagement.",
        "Logic: If User 1 engaged with Post 1 from Brand B1, they are likely to engage with future posts from B1."
    ], TEAL)

    add_card(s5, 8.9, 1.45, 3.85, 3.7, "UPBBP: Similar Brand Factor", [
        "Path: User → Post → Brand → Brand → Post",
        "Theory: Value Homophily & Brand Affinity.",
        "Logic: Uses Wikipedia cosine similarity C(B1, B2) to recommend posts from brands similar to B1."
    ], AMBER)

    add_card(s5, 0.6, 5.4, 12.15, 1.45, "How Neighborhood Aggregation Works (Algorithm 1)", [
        "Starts at the farthest neighbors (e.g., N³_UPBP) and aggregates inward toward the target user u₁ using Max-Pooling + ReLU.",
        "For UPBBP, brand-brand edges are weighted by C(b_i, b_j) so closely related brands pass stronger signals."
    ], NAVY)
    add_footer(s5, 5)

    # -----------------------------------------------------------------------
    # SLIDE 6: How to Use It in Business (Step-by-Step Guide)
    # -----------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6, LIGHT_BG)
    add_header(s6, "5. How to Use GACE in Practice (Implementation Blueprint)",
               "A 5-step operational playbook for marketing & data science teams")

    add_card(s6, 0.6, 1.4, 5.9, 2.55, "Step 1 & 2: Data & Graph Construction", [
        "Collect user-post interactions (likes, comments, shares), post content, and brand IDs.",
        "Segment logs into time windows (e.g., 6-month intervals T1–T4).",
        "Compute brand-to-brand similarity using Wikipedia/text embeddings."
    ], BLUE)

    add_card(s6, 6.8, 1.4, 5.9, 2.55, "Step 3: Automated Feature Enrichment", [
        "Use GloVe embeddings for post text + an LLM (e.g., GPT) to tag 6 post categories: Promotion, Discounts, News, Entertainment, Engagement, Support.",
        "Eliminates manual crowd-worker labeling."
    ], TEAL)

    add_card(s6, 0.6, 4.2, 5.9, 2.55, "Step 4: Train GACE & Extract Insights", [
        "Train metapath GNN + attention layer with Binary Cross-Entropy loss.",
        "Inspect attention weights β per user segment to see whether loyalty, peers, or brand affinity drives engagement."
    ], AMBER)

    add_card(s6, 6.8, 4.2, 5.9, 2.55, "Step 5: Real-Time Campaign Targeting", [
        "When a brand drafts a new post, compute its embedding H_p^(0) and score all users in milliseconds.",
        "Rank users by P(engage) and target the top K% matching your ad budget."
    ], NAVY)
    add_footer(s6, 6)

    # -----------------------------------------------------------------------
    # SLIDE 7: Explainable AI — Attention Weights
    # -----------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7, LIGHT_BG)
    add_header(s7, "6. Explainable AI: Opening the Deep Learning Black Box",
               "Learned attention weights reveal WHY each customer engages (Paper Figure 5)")

    img_attn = os.path.join(charts_dir, "attention_weights.png")
    if os.path.exists(img_attn):
        s7.shapes.add_picture(img_attn, Inches(0.6), Inches(1.4), width=Inches(7.3))

    add_card(s7, 8.15, 1.45, 4.55, 5.1, "Actionable Marketing Insights", [
        "Same Post, Different Motivations: User 1 and User 2 both engage with Post 1, but for completely different reasons.",
        "User 1 (Similar Brand = 0.529): Driven by cross-brand affinity (UPBBP) — ideal for cross-brand partnerships & lookalike brand ads.",
        "User 2 (Brand Loyalty = 0.439, Peer = 0.388): Driven by repeat brand trust (UPBP) & social proof (UPUP) — ideal for VIP loyalty offers.",
        "Theory-guided metapaths make attention weights meaningful for managers."
    ], AMBER)
    add_footer(s7, 7)

    # -----------------------------------------------------------------------
    # SLIDE 8: How Is It Better Than Current Models? (Benchmarks)
    # -----------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s8, LIGHT_BG)
    add_header(s8, "7. How GACE Compares to Current Models",
               "10-fold cross-validation against 8 state-of-the-art baselines (Paper Table 3)")

    img_bench = os.path.join(charts_dir, "paper_benchmark.png")
    if os.path.exists(img_bench):
        s8.shapes.add_picture(img_bench, Inches(0.55), Inches(1.35), width=Inches(8.3))

    add_card(s8, 9.05, 1.4, 3.7, 5.3, "Key Performance Gains", [
        "GACE achieves 0.824 Accuracy, 0.889 Precision, 0.857 Recall, 0.860 F1, and 0.875 AUC.",
        "vs. Traditional MLP: +29.4% Accuracy, +44.3% Precision, +33.6% AUC.",
        "vs. Node Embeddings (DeepWalk, metapath2vec): +17.7% Accuracy.",
        "vs. Advanced GNNs (HAN, MAGNN): +7.43% Accuracy, +3.86% Precision, +6.99% Recall, +4.92% AUC."
    ], BLUE)
    add_footer(s8, 8)

    # -----------------------------------------------------------------------
    # SLIDE 9: Business ROI & Cost-Revenue Analysis
    # -----------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s9, LIGHT_BG)
    add_header(s9, "8. Business ROI & Annoyance Cost Reduction",
               "Quantifying the financial value of higher precision and recall (Paper Section 4.5)")

    img_gains = os.path.join(charts_dir, "cumulative_gains.png")
    if os.path.exists(img_gains):
        s9.shapes.add_picture(img_gains, Inches(0.6), Inches(1.4), width=Inches(7.1))

    add_card(s9, 7.95, 1.45, 4.75, 5.15, "Concrete Financial Impact", [
        "High Precision (0.889): Out of 1,000 targeted users, 889 engage and only 111 are misses.",
        "Budget Efficiency (Point A): Contacting just 40% of users captures 65% of all interested customers — cutting outreach costs by 60%.",
        "Lower Annoyance Costs: Uninterested ad impressions carry a 13% annoyance risk. GACE's high recall (0.857) filters out uninterested users, protecting brand equity."
    ], TEAL)
    add_footer(s9, 9)

    # -----------------------------------------------------------------------
    # SLIDE 10: Live Python Simulation & Key Takeaways
    # -----------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s10, LIGHT_BG)
    add_header(s10, "9. Live Python Simulation & Key Takeaways",
               "Reproducible synthetic Customer-Brand Network (gace_simulation.py)")

    img_sim = os.path.join(charts_dir, "simulation_results.png")
    if os.path.exists(img_sim):
        s10.shapes.add_picture(img_sim, Inches(0.6), Inches(1.45), width=Inches(7.3))

    add_card(s10, 8.15, 1.45, 4.55, 5.1, "Summary for AI & ML in Business", [
        "1. Structure Matters: Modeling users, posts, and brands as a temporal graph beats flat tabular ML.",
        "2. Theory + AI: Domain-guided metapaths (UPUP, UPBP, UPBBP) outperform random graph walks.",
        "3. Explainability: Attention weights tell marketers WHY a user engages.",
        "4. Proven ROI: Higher precision & recall directly cut ad waste and consumer annoyance."
    ], NAVY)
    add_footer(s10, 10)

    out_path = os.path.join(base_dir, "GACE_GNN_Business_Presentation.pptx")
    prs.save(out_path)
    print(f"Presentation saved to: {out_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    build_presentation(base_dir)
