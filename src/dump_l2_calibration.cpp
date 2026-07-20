// dump_l2_calibration.cpp
//
// Standalone diagnostic: connect to the L2, request its version + parameter
// packet, and print THIS unit's per-unit calibration table -- all four stored
// calibration sets (3D/2D x std/wide FOV).
//
// WHY: range_bias and the alpha/beta/xi angle biases are PER-UNIT (they differ
// unit-to-unit, e.g. Karim -281.25 mm vs Mark -365.625 mm). Borrowing another
// unit's numbers (the config's calRangeBias:-525 is Mark's tuned value) injects
// barrel/pincushion distortion. This captures your unit's real factory values
// so you can either use them directly (EnableCalRangeOVR:false) or use the
// "3D std FOV" range_bias as the correct starting point for your own tune.
//
// Run with the l2lidar_node STOPPED (the L2 accepts a single host). Defaults
// match config/l2lidar_node.yaml; override on the CLI:
//   ros2 run l2lidar_node dump_l2_calibration [host_ip host_port l2_ip l2_port]
//
#include <QCoreApplication>
#include <QTimer>
#include <QString>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include "L2lidar.h"
#include "unitree_lidar_protocolL2.h"

static void printCal(const char* label, const LidarCalibParam& c)
{
    std::printf("  %-12s  range_bias = %10.4f mm    range_scale = %.6f\n",
                label, static_cast<double>(c.range_bias),
                static_cast<double>(c.range_scale));
    std::printf("  %-12s  a_axis=%.6f b_axis=%.6f theta_bias=%.6f\n",
                "", static_cast<double>(c.a_axis_dist),
                static_cast<double>(c.b_axis_dist),
                static_cast<double>(c.theta_angle_bias));
    std::printf("  %-12s  alpha_bias=%.6f beta=%.6f xi=%.6f\n\n",
                "", static_cast<double>(c.alpha_angle_bias),
                static_cast<double>(c.beta_angle),
                static_cast<double>(c.xi_angle));
}

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);

    const QString  hostIP   = (argc > 1) ? QString(argv[1]) : QStringLiteral("192.168.1.2");
    const uint32_t hostPort = (argc > 2) ? std::strtoul(argv[2], nullptr, 10) : 6201u;
    const QString  l2IP     = (argc > 3) ? QString(argv[3]) : QStringLiteral("192.168.1.62");
    const uint32_t l2Port   = (argc > 4) ? std::strtoul(argv[4], nullptr, 10) : 6101u;

    L2lidar lidar;
    bool gotVersion = false;
    bool gotParams  = false;

    auto finalize = [&]() {
        if (!(gotVersion && gotParams)) return;

        const LidarVersionData v = lidar.version();
        const LidarParamData   p = lidar.L2ParamsPacket().data;

        std::printf("\n================ L2 unit snapshot ================\n");
        std::printf("FW (sw): %u.%u.%u.%u    HW: %u.%u.%u.%u\n",
            (unsigned)v.sw_version[0], (unsigned)v.sw_version[1],
            (unsigned)v.sw_version[2], (unsigned)v.sw_version[3],
            (unsigned)v.hw_version[0], (unsigned)v.hw_version[1],
            (unsigned)v.hw_version[2], (unsigned)v.hw_version[3]);
        std::printf("Name: %.24s   Date: %.8s\n",
            reinterpret_cast<const char*>(v.name),
            reinterpret_cast<const char*>(v.date));
        std::printf("Product (reserve): %.40s\n",
            reinterpret_cast<const char*>(v.reserve));
        std::printf("workmode=%u   RangeMin=%.3f m   RangeMax=%.3f m\n\n",
            (unsigned)p.workmode, static_cast<double>(p.RangeMin),
            static_cast<double>(p.RangeMax));

        std::printf("--- Per-unit calibration sets (range_bias/angle biases are PER-UNIT) ---\n\n");
        printCal("3D std FOV",  p.Calib3DstdFOV);   // active when frame3d:true + std FOV
        printCal("3D wide FOV", p.Calib3DwideFOV);
        printCal("2D std FOV",  p.Calib2DstdFOV);
        printCal("2D wide FOV", p.Calib2DwideFOV);
        std::printf("==================================================\n\n");
        std::printf("Next: set EnableCalRangeOVR:false to use this unit's own calibration,\n"
                    "OR set calRangeBias to the '3D std FOV' range_bias above as your\n"
                    "starting point, then tune to flatten barrel/pincushion on a flat wall.\n");

        lidar.DisconnectL2();
        app.quit();
    };

    QObject::connect(&lidar, &L2lidar::versionReceived, &app, [&]() {
        gotVersion = true; finalize();
    });
    QObject::connect(&lidar, &L2lidar::L2ParamsReceived, &app, [&]() {
        gotParams = true; finalize();
    });

    lidar.LidarSetCmdConfig(hostIP, hostPort, l2IP, l2Port);
    if (!lidar.ConnectL2()) {
        std::fprintf(stderr, "ConnectL2 failed: %s\n",
                     lidar.GetLastUDPError().toStdString().c_str());
        return 1;
    }
    std::printf("Connected to L2 %s:%u (host %s:%u). Requesting version + params...\n",
                l2IP.toStdString().c_str(), l2Port,
                hostIP.toStdString().c_str(), hostPort);

    lidar.LidarGetVersion();
    lidar.GetL2Params();

    QTimer::singleShot(6000, &app, [&]() {
        std::fprintf(stderr,
            "\nTimeout after 6 s (version=%s, params=%s).\n"
            "Check: node stopped? L2 powered and reachable at the configured IP?\n"
            "Some firmware only answers GetL2Params while rotating -- try starting rotation.\n",
            gotVersion ? "ok" : "MISSING", gotParams ? "ok" : "MISSING");
        lidar.DisconnectL2();
        app.exit(2);
    });

    return app.exec();
}
