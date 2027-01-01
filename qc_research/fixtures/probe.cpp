#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include <fstream>
#include <iomanip>
using namespace ATV;
namespace pwc = ATV::cpu::pw;
int main(int argc, char** argv)
{
    int nb = argc > 1 ? std::stoi(argv[1]) : 12;
    double cut = argc > 2 ? std::stod(argv[2]) : 12.;
    cpu::Frame f(2);
    Mat3 cell;
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3; i++)
            cell(i, j) = i == j ? 0. : 2.715;
    f.box.set_cell(cell);
    for (int i = 0; i < 2; i++)
    {
        f.span(kAtom_atomic_number)[i] = 14;
        f.span(kAtom_mass)[i] = 28.0855;
        f.span(kAtom_x)[i] = i * 1.3575;
        f.span(kAtom_y)[i] = i * 1.3575;
        f.span(kAtom_z)[i] = i * 1.3575;
    }
    pwc::PW method{{std::make_shared<pwc::GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4")}, cut};
    method.set_convergence(1e-8);
    method.set_max_iter(150);
    auto ground = pwc::internal::solve_ground_state(f, method);
    std::cerr << "SCF " << ground.scf.converged << " iterations " << ground.scf.iterations << " Ry "
              << std::setprecision(14) << ground.scf.energy << std::endl;
    if (!ground.scf.converged)
        return 2;
    auto& ws = *ground.workspace;
    auto& dg = ground.setup->gv0;
    std::ofstream v("xc.dat");
    v << std::setprecision(17);
    for (size_t i = 0; i < dg.g.size(); ++i)
        v << dg.h[i] << " " << dg.k[i] << " " << dg.l[i] << " " << dg.g[i].dot(dg.g[i]) << " "
          << ws.V_xc_G.data()[i].real() << " " << ws.V_xc_G.data()[i].imag() << "\n";
    pwc::internal::DavidsonSolver dav(nb, 1e-10, 120);
    dav.prepare(ws);
    ws.bind(ground.setup->mesh.point(0));
    dav.step(ws);
    auto& g = *ws.gvec;
    std::ofstream out("bands.dat");
    out << std::setprecision(17) << ws.omega << " " << nb << " " << ws.n_g << "\n";
    for (int b = 0; b < nb; b++)
    {
        auto c = ws.wfc.data() + b * ws.n_g;
        std::vector<std::complex<double>> h(ws.n_g);
        pwc::internal::pw_apply_h(ws, c, h.data());
        double r = 0;
        for (int j = 0; j < ws.n_g; j++)
            r += std::norm(h[j] - ws.eigenvalues[b] * c[j]);
        std::cerr << b << " " << ws.eigenvalues[b] << " " << sqrt(r) << "\n";
        if (!(sqrt(r) < 1e-7))
            return 3;
        out << ws.eigenvalues[b] << " ";
    }
    out << "\n";
    for (int i = 0; i < ws.n_g; i++)
    {
        out << g.h[i] << " " << g.k[i] << " " << g.l[i];
        for (int b = 0; b < nb; b++)
        {
            auto z = ws.wfc.data()[b * ws.n_g + i];
            out << " " << z.real() << " " << z.imag();
        }
        out << "\n";
    }
}
